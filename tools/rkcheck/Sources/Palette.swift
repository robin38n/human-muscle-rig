// Builds the palette image: pixel(row r from top, cell c) = cellColor * factor(r), see metadata.palette.
import CoreGraphics

enum PaletteBuilder {
    /// `highlight` cells take `highlightColor`; every other cell keeps its layer's default colour.
    /// With `isolate`, highlighted cells use the brighter shade ramp: their baked occlusion came from
    /// neighbours that are hidden in that mode.
    static func image(_ meta: Metadata, highlight: Set<Int>, highlightColor: [Int], isolate: Bool = false) -> CGImage {
        let p = meta.palette
        var px = [UInt8](repeating: 0, count: p.width * p.height * 4)
        for row in 0..<p.rows {
            for cell in 0..<p.cells {
                let floor = isolate && highlight.contains(cell) ? p.isolateShadeMin : p.shadeMin
                let factor = floor + (1 - floor) * Double(row) / Double(p.rows - 1)
                let base = highlight.contains(cell) ? highlightColor : (meta.layer(ofCell: cell)?.defaultColor ?? [128, 128, 128])
                for k in 0..<p.cellPixels {
                    let o = (row * p.width + cell * p.cellPixels + k) * 4
                    for c in 0..<3 { px[o + c] = UInt8((Double(base[c]) * factor).rounded()) }
                    px[o + 3] = 255
                }
            }
        }
        let ctx = CGContext(data: &px, width: p.width, height: p.height, bitsPerComponent: 8, bytesPerRow: p.width * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        return ctx.makeImage()!
    }

    /// Opacity mask for the isolate mode: white where a cell is visible, black where hidden.
    static func mask(_ meta: Metadata, hidden: Set<Int>) -> CGImage {
        let p = meta.palette
        var px = [UInt8](repeating: 255, count: p.width * p.height * 4)
        for row in 0..<p.rows {
            for cell in hidden {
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
