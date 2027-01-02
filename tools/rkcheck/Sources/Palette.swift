import CoreGraphics

extension CGImage {
    static func painted(_ pixels: [UInt8], width: Int, height: Int, space: CFString = CGColorSpace.sRGB,
                        alpha: CGImageAlphaInfo = .premultipliedLast) -> CGImage {
        var pixels = pixels
        return pixels.withUnsafeMutableBytes { bytes in
            CGContext(data: bytes.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                      space: CGColorSpace(name: space)!, bitmapInfo: alpha.rawValue)!.makeImage()!
        }
    }
}

enum PaletteBuilder {
    struct Role {
        let color: [Int]
        let light: [Int]
        let cells: [Int: Double]

        func color(at intensity: Double) -> [Int] {
            zip(light, color).map { Int((Double($0) + Double($1 - $0) * intensity + 0.5).rounded(.down)) }
        }
    }

    static func check(_ meta: Metadata, highlighted: [Int]) throws {
        let p = meta.palette
        guard p.cells > 0, p.cellPixels > 0, p.cellPixels <= p.width / p.cells, p.rows > 1, p.rows <= p.height else {
            throw RKError("\(p.cells) cells in \(p.rows) rows do not fit a palette of \(p.width)x\(p.height) pixels")
        }
        var cells = highlighted + meta.structures.map(\.cell)
        cells += (meta.patches ?? []).map(\.cell)
        for range in meta.layers.flatMap(\.ranges) {
            guard range.count == 2, range[0] <= range[1] else { throw RKError("\(range) is no range of cells") }
            cells += range
        }
        guard cells.allSatisfy({ (0..<p.cells).contains($0) }) else {
            throw RKError("a cell lies outside the palette of \(p.cells) cells")
        }
    }

    static func roles(_ meta: Metadata, _ given: [String: [String: Double]]?, ramps: [String: Shots.Ramp],
                      normal: Bool) -> [Role] {
        guard let given else { return [] }
        let byId = Dictionary(meta.structures.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        return ["drives", "assists", "holds", "stretched"].compactMap { name in
            guard let ids = given[name], let ramp = ramps[name] else { return nil }
            var cells: [Int: Double] = [:]
            for (id, intensity) in ids {
                guard let s = byId[id] else { continue }
                let covers = normal ? (s.surface ?? []).compactMap { byId[$0]?.cell } : []
                for cell in [s.cell] + covers { cells[cell] = max(cells[cell] ?? 0, intensity) }
            }
            return Role(color: ramp.full, light: ramp.light, cells: cells)
        }
    }

    private struct Paint {
        let base: [Int]
        let floor: Double
    }

    static func image(_ meta: Metadata, highlight: Set<Int>, highlightColor: [Int], roles: [Role] = [],
                      isolate: Bool = false) -> CGImage {
        let p = meta.palette
        func own(_ cell: Int) -> [Int]? {
            if highlight.contains(cell) { return highlightColor }
            guard let role = roles.first(where: { $0.cells[cell] != nil }) else { return nil }
            return role.color(at: role.cells[cell]!)
        }
        var paints = (0..<p.cells).map { cell -> Paint in
            let color = own(cell)
            return Paint(base: color ?? meta.color(ofCell: cell) ?? [128, 128, 128],
                         floor: isolate && color != nil ? p.isolateShadeMin : p.shadeMin)
        }
        for patch in meta.patches ?? [] where patch.cell < p.cells {
            guard let cover = meta.cell(ofStructure: patch.covering) else { continue }
            paints[patch.cell] = paints[cover]
            if isolate { continue }
            if patch.deep.compactMap({ meta.cell(ofStructure: $0) }).contains(where: highlight.contains) {
                paints[patch.cell] = Paint(base: highlightColor, floor: p.shadeMin)
            }
        }
        var px = [UInt8](repeating: 0, count: p.width * p.height * 4)
        for row in 0..<p.rows {
            for cell in 0..<p.cells {
                let paint = paints[cell]
                let factor = paint.floor + (1 - paint.floor) * Double(row) / Double(p.rows - 1)
                for k in 0..<p.cellPixels {
                    let o = (row * p.width + cell * p.cellPixels + k) * 4
                    for c in 0..<3 { px[o + c] = UInt8((Double(paint.base[c]) * factor).rounded()) }
                    px[o + 3] = 255
                }
            }
        }
        return .painted(px, width: p.width, height: p.height)
    }

    static func withPatches(_ meta: Metadata, _ cells: Set<Int>) -> Set<Int> {
        var out = cells
        for patch in meta.patches ?? [] {
            if let cover = meta.cell(ofStructure: patch.covering), cells.contains(cover) { out.insert(patch.cell) }
        }
        return out
    }

    static func mask(_ meta: Metadata, black: Set<Int>) -> CGImage {
        let p = meta.palette
        var px = [UInt8](repeating: 255, count: p.width * p.height * 4)
        for row in 0..<p.rows {
            for cell in black {
                for k in 0..<p.cellPixels {
                    let o = (row * p.width + cell * p.cellPixels + k) * 4
                    px[o] = 0; px[o + 1] = 0; px[o + 2] = 0
                }
            }
        }
        return .painted(px, width: p.width, height: p.height, space: CGColorSpace.linearSRGB, alpha: .noneSkipLast)
    }
}
