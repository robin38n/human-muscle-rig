// Builds the palette image: pixel(row r from top, cell c) = cellColor * factor(r), see metadata.palette.
import CoreGraphics

enum PaletteBuilder {
    /// A role shown in a colour of its own (viewer/src/engine/roles.ts): the cells that have it.
    struct Role {
        let color: [Int]
        let cells: Set<Int>
    }

    private struct Paint {
        let base: [Int]
        let floor: Double
    }

    /// `highlight` cells take `highlightColor`, cells with a role the colour of the first role that has them
    /// (`roles`, strongest first); every other cell keeps its layer's default colour.
    /// With `isolate`, those cells use the brighter shade ramp: their baked occlusion came from
    /// neighbours that are hidden in that mode.
    ///
    /// Patch cells (`meta.patches`) follow docs/INTEGRATION.md "Patches". Normal view: the highlight of the covering
    /// or of a deep structure, else the strongest role among them, else what the covering structure's cell shows.
    /// With `isolate` (also x-ray): what the covering cell shows. Opacity masks follow the same rule, see `withPatches`.
    static func image(_ meta: Metadata, highlight: Set<Int>, highlightColor: [Int], roles: [Role] = [],
                      isolate: Bool = false) -> CGImage {
        let p = meta.palette
        func own(_ cell: Int) -> [Int]? {
            highlight.contains(cell) ? highlightColor : roles.first { $0.cells.contains(cell) }?.color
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
            } else if let role = roles.first(where: { !$0.cells.isDisjoint(with: cells) }) {
                paints[patch.cell] = Paint(base: role.color, floor: p.shadeMin)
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
