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
    static func mapLayers(_ layers: [Metadata.Layer], model: ModelComponent) -> LayerMapping {
        var byPartId: [String: Int] = [:]
        for m in model.mesh.contents.models { for p in m.parts { byPartId[p.id] = p.materialIndex } }
        var result: [String: Int] = [:]
        for layer in layers {
            let prim = String(layer.usdPrim.split(separator: "/").last ?? "")
            if let i = byPartId[prim] { result[layer.id] = i }
        }
        if result.count == layers.count {
            let agrees = layers.allSatisfy { result[$0.id] == $0.index }
            return LayerMapping(materialIndexOfLayer: result,
                                method: "part id == last component of layer.usdPrim -> part.materialIndex; "
                                    + (agrees ? "agrees with layers[i].index order" : "DIFFERS from layers[i].index order"))
        }
        return LayerMapping(materialIndexOfLayer: Dictionary(uniqueKeysWithValues: layers.map { ($0.id, $0.index) }),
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

    static func maskTexture(_ image: CGImage) throws -> MaterialParameters.Texture {
        .init(try TextureResource(image: image, options: .init(semantic: .raw, mipmapsMode: .none)), sampler: sampler)
    }

    /// Builds the material list for one shot from the file's original materials.
    ///
    /// Reference shots omit skin and fat. In isolate and xray soft layers draw only the highlighted cells and the
    /// patch cells of highlighted coverings. xray adds the veil, see `veil`. With `doubleSided` (the lighter model)
    /// no face is culled, as an app that replaces its material does (docs/INTEGRATION.md).
    static func configure(originals: [any Material], layers: [Metadata.Layer], mapping: LayerMapping, meta: Metadata,
                          shots: Shots, shot: Shots.Shot, doubleSided: Bool = false) throws -> [any Material] {
        let highlight = Set(shot.highlightCells)
        let solidOnly = shot.mode != "normal"
        let roles = PaletteBuilder.roles(meta, shot.roles, ramps: shots.roleColors, normal: !solidOnly)
        var out = originals
        for layer in layers {
            guard let i = mapping.materialIndexOfLayer[layer.id], var m = originals[i] as? PhysicallyBasedMaterial else {
                throw RKError("material for layer \(layer.id) is not a PhysicallyBasedMaterial")
            }
            let image = PaletteBuilder.image(meta, highlight: highlight, highlightColor: shots.highlightColor,
                                             roles: roles, isolate: solidOnly)
            m.baseColor = .init(tint: .white, texture: .init(try texture(image), sampler: sampler))
            m.blending = .opaque
            m.opacityThreshold = nil
            if doubleSided { m.faceCulling = .none }
            if layer.cover == true {
                m.blending = .transparent(opacity: .init(scale: 0))
                m.opacityThreshold = 0.5
            } else if solidOnly && layer.id != "bones" {
                // Cutout needs a separate opacity texture: alpha in the base colour texture is ignored for
                // the threshold test (everything gets discarded), and using the colour palette as opacity
                // reads its colour, not its alpha. A raw white/black mask plus opacityThreshold works.
                let hidden = Set(layer.cells[0]...layer.cells[1]).subtracting(PaletteBuilder.withPatches(meta, highlight))
                let mask = try maskTexture(PaletteBuilder.mask(meta, black: hidden))
                m.blending = .transparent(opacity: .init(scale: 1.0, texture: mask))
                m.opacityThreshold = 0.5
            }
            out[i] = m
        }
        return out
    }

    /// Materials of the x-ray veil: a second instance of the figure that draws the soft layers translucent,
    /// except the highlighted cells (and the patches of highlighted coverings), which the main instance shows
    /// solid. Nil outside x-ray.
    ///
    /// One instance cannot do both: a blended material does not sort its own triangles, so a solid
    /// structure inside a translucent layer of the same material mostly disappears.
    static func veil(originals: [any Material], layers: [Metadata.Layer], mapping: LayerMapping, meta: Metadata,
                     shots: Shots, shot: Shots.Shot) throws -> [any Material]? {
        guard shot.mode == "xray" else { return nil }
        let solid = PaletteBuilder.withPatches(meta, Set(shot.highlightCells))
        let image = PaletteBuilder.image(meta, highlight: [], highlightColor: shots.highlightColor)
        var out = originals
        for layer in layers {
            guard let i = mapping.materialIndexOfLayer[layer.id], var m = originals[i] as? PhysicallyBasedMaterial else {
                throw RKError("material for layer \(layer.id) is not a PhysicallyBasedMaterial")
            }
            m.baseColor = .init(tint: .white, texture: .init(try texture(image), sampler: sampler))
            if layer.id == "bones" || layer.cover == true {
                m.blending = .transparent(opacity: .init(scale: 0))
                m.opacityThreshold = 0.5  // discards the whole layer
            } else {
                let mask = try maskTexture(PaletteBuilder.mask(meta, black: solid))
                m.blending = .transparent(opacity: .init(scale: shots.xrayOpacity, texture: mask))
                m.opacityThreshold = nil
            }
            out[i] = m
        }
        return out
    }
}
