// Layer -> material mapping and the per-mode material recipes (normal / xray / isolate).
import CoreGraphics
import Foundation
import Metal
import RealityKit

/// Which entry of `ModelComponent.materials` belongs to which metadata layer, and how that was found.
struct LayerMapping {
    let materialIndexOfLayer: [String: Int]
    let method: String
}

@MainActor enum Materials {
    /// The part id equals the USD mesh prim name (last component of `layer.usdPrim`); fall back to `layer.index`.
    static func mapLayers(_ meta: Metadata, model: ModelComponent) -> LayerMapping {
        var byPartId: [String: Int] = [:]
        for m in model.mesh.contents.models { for p in m.parts { byPartId[p.id] = p.materialIndex } }
        var result: [String: Int] = [:]
        for layer in meta.layers {
            let prim = String(layer.usdPrim.split(separator: "/").last ?? "")
            if let i = byPartId[prim] { result[layer.id] = i }
        }
        if result.count == meta.layers.count {
            let agrees = meta.layers.allSatisfy { result[$0.id] == $0.index }
            return LayerMapping(materialIndexOfLayer: result,
                                method: "part id == last component of layer.usdPrim -> part.materialIndex; "
                                    + (agrees ? "agrees with layers[i].index order" : "DIFFERS from layers[i].index order"))
        }
        return LayerMapping(materialIndexOfLayer: Dictionary(uniqueKeysWithValues: meta.layers.map { ($0.id, $0.index) }),
                            method: "fallback: layers[i].index (part ids did not match usdPrim names)")
    }

    static let sampler: MaterialParameters.Texture.Sampler = {
        let d = MTLSamplerDescriptor()
        d.minFilter = .linear; d.magFilter = .linear; d.mipFilter = .notMipmapped
        d.sAddressMode = .clampToEdge; d.tAddressMode = .clampToEdge
        return .init(d)
    }()

    static func texture(_ image: CGImage) throws -> TextureResource {
        try TextureResource(image: image, options: .init(semantic: .color, mipmapsMode: .none))
    }

    /// Builds the material list for one shot from the file's original materials.
    static func configure(originals: [any Material], mapping: LayerMapping, meta: Metadata, shots: Shots,
                          shot: Shots.Shot) throws -> [any Material] {
        let highlight = Set(shot.highlightCells)
        let soft = Set(meta.layers.filter { $0.id != "bones" }.map(\.id))
        var out = originals
        for layer in meta.layers {
            guard let i = mapping.materialIndexOfLayer[layer.id], var m = originals[i] as? PhysicallyBasedMaterial else {
                throw RKError("material for layer \(layer.id) is not a PhysicallyBasedMaterial")
            }
            let isSoft = soft.contains(layer.id)
            let image = PaletteBuilder.image(meta, highlight: highlight, highlightColor: shots.highlightColor,
                                             isolate: shot.mode == "isolate")
            m.baseColor = .init(tint: .white, texture: .init(try texture(image), sampler: sampler))
            m.blending = .opaque
            m.opacityThreshold = nil
            switch shot.mode {
            case "xray" where isSoft:
                m.blending = .transparent(opacity: .init(scale: shots.xrayOpacity))
            case "isolate" where isSoft:
                // Cutout needs a separate opacity texture: alpha in the base colour texture is ignored for
                // the threshold test (everything gets discarded), and using the colour palette as opacity
                // reads its colour, not its alpha. A raw white/black mask plus opacityThreshold works.
                let hidden = Set(layer.cells[0]...layer.cells[1]).subtracting(highlight)
                let mask = try TextureResource(image: PaletteBuilder.mask(meta, hidden: hidden),
                                               options: .init(semantic: .raw, mipmapsMode: .none))
                m.blending = .transparent(opacity: .init(scale: 1.0, texture: .init(mask, sampler: sampler)))
                m.opacityThreshold = 0.5
            default: break
            }
            out[i] = m
        }
        return out
    }
}
