// Rings that hang on straps and bands (docs/INTEGRATION.md, "Equipment"): what a prop is made of, where a hold on a ring
// holds the hand, where an app draws the ring and its strap, the nodes `ring` and `strap` under the ring's node of the
// setup file, and where it draws a band between its ends. The document's Swift is in this file (tests/test_docs_refs.py);
// pipeline/props.py `Prop.grip`, `Prop.held` and `Prop.stretched` are the reference.
import CoreGraphics
import RealityKit
import simd

/// What a prop is made of, an entry of the metadata's `finishes`: colours in sRGB, 0 to 255.
struct Finish: Decodable {
    struct Tones: Decodable { let color: [CGFloat]; let deep: [CGFloat]? }
    let color: [CGFloat]
    let deep: [CGFloat]?
    let dark: Tones?
    let metalness, roughness: Float

    @MainActor func material(deep back: Bool = false, darkScene: Bool = false) -> PhysicallyBasedMaterial {
        let tones = (darkScene ? dark : nil) ?? Tones(color: color, deep: deep)
        let c = ((back ? tones.deep : nil) ?? tones.color).map { $0 / 255 }
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: .init(red: c[0], green: c[1], blue: c[2], alpha: 1))
        material.metallic = .init(floatLiteral: metalness)
        material.roughness = .init(floatLiteral: roughness)
        return material
    }
}

enum Ring {
    static let strapWidth: Float = 0.038, strapThickness: Float = 0.003

    /// Where a ring is held when its strap is taut: the middle of its tube opposite the strap, `swing` metres (x, z)
    /// from straight below `top`, leaning `tilt` degrees off its strap.
    static func grip(top: SIMD3<Float>, strap: Float, radius: Float, swing: SIMD2<Float> = .zero, tilt: Float = 0) -> SIMD3<Float> {
        let phi = tilt * .pi / 180
        let reach = 2 * radius * cos(phi) + (strap * strap - pow(2 * radius * sin(phi), 2)).squareRoot()
        let down = (reach * reach - swing.x * swing.x - swing.y * swing.y).squareRoot()
        return top + SIMD3<Float>(swing.x, -down, swing.y)
    }

    /// The local transforms of the nodes `ring` and `strap` (under the ring's node at `top`) for a ring held at
    /// `grip` by a hand whose line is `along` and whose back faces `back` (world, unit), leaning `tilt` degrees.
    static func held(top: SIMD3<Float>, strap: Float, radius: Float, grip: SIMD3<Float>, along: SIMD3<Float>,
                     back: SIMD3<Float>, tilt: Float) -> (ring: Transform, strap: Transform) {
        let s = normalize(top - grip)
        let tangent = normalize(along - dot(along, s) * s)  // the hand's line square to the line to the top
        var k = cross(s, tangent)
        if dot(k, back) < 0 { k = -k }  // towards the back of the hand
        let phi = tilt * .pi / 180
        let up = cos(phi) * s + sin(phi) * k  // from the grip to the ring's middle
        let end = grip + 2 * radius * up  // where the strap meets the ring
        let alongStrap = normalize(top - end)
        let ringTurn = simd_quatf(simd_float3x3(cross(up, tangent), up, tangent))
        let strapTurn = simd_quatf(simd_float3x3(cross(alongStrap, tangent), alongStrap, tangent))
        return (Transform(scale: .one, rotation: ringTurn, translation: grip + radius * up - top),
                Transform(scale: [1, length(top - end) / strap, 1], rotation: strapTurn, translation: .zero))
    }

    /// The same transforms for a ring that nothing holds: hanging plumb, as the setup file holds it.
    static func hanging(strap: Float, radius: Float) -> (ring: Transform, strap: Transform) {
        (Transform(translation: [0, -(strap + radius), 0]), Transform())
    }
}

enum Band {
    /// The transform of a cylinder of height 1 along y, centred on its origin and of the band's radius at rest, under
    /// the band's node at `top`, for a band to `end` (world): thinner as it stretches; nil where it is slack or
    /// stretched past `longest`, and not drawn.
    static func drawn(top: SIMD3<Float>, end: SIMD3<Float>, length: Float, longest: Float) -> Transform? {
        let d = end - top
        let now = simd_length(d)
        guard now >= length, now <= longest else { return nil }
        let thin = (length / now).squareRoot()
        return Transform(scale: [thin, now, thin], rotation: simd_quatf(from: [0, 1, 0], to: d / now), translation: d / 2)
    }
}

/// The joints in the world (model space of `base`) for local joint transforms in the order of the metadata's joints.
func jointWorld(_ meta: Metadata, _ local: [Transform], base: simd_float4x4 = matrix_identity_float4x4) -> [String: simd_float4x4] {
    var byPath: [String: simd_float4x4] = [:], out: [String: simd_float4x4] = [:]
    for (j, joint) in meta.joints.enumerated() {  // parents come before their children
        let parent = joint.path.split(separator: "/").dropLast().joined(separator: "/")
        let world = (byPath[parent] ?? base) * local[j].matrix
        byPath[joint.path] = world
        out[joint.name] = world
    }
    return out
}

/// The transforms of the nodes `ring` and `strap` of every ring among a setup's props, held as `hold` (the metadata's
/// form) says by the joints `world`, else hanging.
func ringParts(_ meta: Metadata, props: [Metadata.Setup.Prop], hold: [String: HoldTarget]?, world: [String: simd_float4x4])
    -> [String: (ring: Transform, strap: Transform)] {
    var out: [String: (ring: Transform, strap: Transform)] = [:]
    for prop in props where prop.kind == "ring" {
        guard let length = prop.strap, let radius = prop.radius else { continue }
        out[prop.id] = Ring.hanging(strap: length, radius: radius)
        if let (anchor, target) = hold?.first(where: { $0.value.prop == prop.id && $0.value.tilt != nil }),
           let place = meta.anchors[anchor], let joint = place.joint, let m = world[joint],
           let offset = place.offset, let along = place.along, let back = place.back {
            let turn = simd_float3x3(m.columns.0.xyz, m.columns.1.xyz, m.columns.2.xyz)
            let grip = (m * SIMD4<Float>(SIMD3<Float>(offset), 1)).xyz
            out[prop.id] = Ring.held(top: SIMD3<Float>(prop.at), strap: length, radius: radius, grip: grip,
                                     along: normalize(turn * SIMD3<Float>(along)), back: normalize(turn * SIMD3<Float>(back)),
                                     tilt: target.tilt ?? 0)
        }
    }
    return out
}

/// Every band among a setup's props: its free end, the point of its anchor by the joints `world`, and its strand as drawn.
func bandParts(_ meta: Metadata, props: [Metadata.Setup.Prop], world: [String: simd_float4x4])
    -> [String: (end: SIMD3<Float>, strand: Transform?)] {
    var out: [String: (end: SIMD3<Float>, strand: Transform?)] = [:]
    for prop in props where prop.kind == "band" {
        guard let name = prop.anchor, let place = meta.anchors[name], let joint = place.joint, let m = world[joint],
              let offset = place.offset, let length = prop.length, let longest = prop.longest else { continue }
        let end = (m * SIMD4<Float>(SIMD3<Float>(offset), 1)).xyz
        out[prop.id] = (end, Band.drawn(top: SIMD3<Float>(prop.at), end: end, length: length, longest: longest))
    }
    return out
}

extension FigureScene {
    /// Puts the rings of a setup where `hold` (the metadata's form) holds them, else hanging, and draws its bands.
    func placeEquipment(setup name: String?, hold: [String: HoldTarget]?) {
        guard let name, let entity = setups[name], let props = meta.setups[name]?.props else { return }
        let world = jointWorld(meta, rig.jointTransforms, base: rig.transformMatrix(relativeTo: nil))
        for (id, parts) in bandParts(meta, props: props, world: world) {
            guard let node = Self.collect(entity).first(where: { $0.name == id }),
                  let prop = props.first(where: { $0.id == id }), let radius = prop.radius,
                  let finish = meta.finishes[prop.finish ?? "plain"] else { continue }
            var strand = node.children.first(where: { $0.name == "band" })
            if strand == nil {
                let made = ModelEntity(mesh: .generateCylinder(height: 1, radius: radius), materials: [finish.material()])
                made.name = "band"
                node.addChild(made)
                strand = made
            }
            strand?.isEnabled = parts.strand != nil
            if let transform = parts.strand { strand?.transform = transform }
        }
        for (id, parts) in ringParts(meta, props: props, hold: hold, world: world) {
            guard let node = Self.collect(entity).first(where: { $0.name == id }),
                  let ring = node.children.first(where: { $0.name == "ring" }),
                  let strap = node.children.first(where: { $0.name == "strap" }) else { continue }
            ring.transform = parts.ring
            strap.transform = parts.strap
        }
    }
}

private extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}
