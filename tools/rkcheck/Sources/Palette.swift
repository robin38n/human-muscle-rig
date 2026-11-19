// Builds the palette image: pixel(row r from top, cell c) = cellColor * factor(r), see metadata.palette.
import CoreGraphics

enum PaletteBuilder {
    /// A role shown in a colour of its own (viewer/src/engine/roles.ts): the cells that have it, each with an
    /// intensity from 0 to 1, shown from the `light` colour at 0 to the full `color` at 1.
    struct Role {
        let color: [Int]
        let light: [Int]
        let cells: [Int: Double]

        init(color: [Int], light: [Int], cells: [Int: Double]) {
            self.color = color
            self.light = light
            self.cells = cells
        }

        /// Every cell at intensity 1.
        init(color: [Int], cells: Set<Int>) {
            self.init(color: color, light: color, cells: Dictionary(uniqueKeysWithValues: cells.map { ($0, 1.0) }))
        }

        /// The colour at an intensity, rounded half up as the viewer does.
        func color(at intensity: Double) -> [Int] {
            zip(light, color).map { Int((Double($0) + Double($1 - $0) * intensity + 0.5).rounded(.down)) }
        }
    }

    /// A shot's roles (structure ids with their intensity, by role name) in the order drives, assists, holds,
    /// stretched, each in its colours from `ramps`. In the normal view the fasciae a structure lies under take its
    /// role too, at the highest intensity among the structures beneath.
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

    /// `highlight` cells take `highlightColor`, cells with a role the colour of the first role that has them
    /// (`roles`, strongest first) at the cell's intensity; every other cell keeps its layer's default colour.
    /// With `isolate`, those cells use the brighter shade ramp: their baked occlusion came from
    /// neighbours that are hidden in that mode.
    ///
    /// Patch cells (`meta.patches`) follow docs/INTEGRATION.md "Patches". Normal view: the highlight of the covering
    /// or of a deep structure, else the strongest role among them at the highest intensity among those that have
    /// it, else what the covering structure's cell shows. With `isolate` (also x-ray): what the covering cell shows.
    /// Opacity masks follow the same rule, see `withPatches`.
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
            return Paint(base: color ?? meta.layer(ofCell: cell)?.defaultColor ?? [128, 128, 128],
                         floor: isolate && color != nil ? p.isolateShadeMin : p.shadeMin)
        }
        for patch in meta.patches ?? [] where patch.cell < p.cells {
            guard let cover = meta.cell(ofStructure: patch.covering) else { continue }
            paints[patch.cell] = paints[cover]
            if isolate { continue }
            let cells = [cover] + patch.deep.compactMap { meta.cell(ofStructure: $0) }
            if cells.contains(where: highlight.contains) {
                paints[patch.cell] = Paint(base: highlightColor, floor: p.shadeMin)
            } else if let role = roles.first(where: { r in cells.contains { r.cells[$0] != nil } }) {
                let intensity = cells.compactMap { role.cells[$0] }.max()!
                paints[patch.cell] = Paint(base: role.color(at: intensity), floor: p.shadeMin)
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
        let ctx = CGContext(data: &px, width: p.width, height: p.height, bitsPerComponent: 8, bytesPerRow: p.width * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return ctx.makeImage()!
    }

    /// `cells` and the patch cells that copy them, for an opacity mask in isolate and x-ray: a patch cell is shown
    /// or hidden like its covering cell.
    static func withPatches(_ meta: Metadata, _ cells: Set<Int>) -> Set<Int> {
        var out = cells
        for patch in meta.patches ?? [] {
            if let cover = meta.cell(ofStructure: patch.covering), cells.contains(cover) { out.insert(patch.cell) }
        }
        return out
    }

    /// Opacity mask: black for the listed cells, white for every other cell.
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
        let ctx = CGContext(data: &px, width: p.width, height: p.height, bitsPerComponent: 8, bytesPerRow: p.width * 4,
                            space: CGColorSpace(name: CGColorSpace.linearSRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return ctx.makeImage()!
    }
}
