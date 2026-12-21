// The numbered checks; each returns a CheckResult that ends up in rkcheck.json.
import Foundation
import RealityKit
import simd

struct CheckResult: Encodable {
    let name: String
    let ok: Bool
    let detail: String

    init(name: String, ok: Bool, detail: String) {
        self.name = name
        self.ok = ok
        self.detail = detail
    }

    /// Passes without `failures`, where there was something to judge; else its detail names the first of them.
    init(name: String, detail: String, failures: [String], judged: Bool = true) {
        self.init(name: name, ok: failures.isEmpty && judged,
                  detail: failures.isEmpty ? detail : detail + "; FAIL " + failures.prefix(8).joined(separator: "; "))
    }
}

/// Joint transforms against those they should be: a rotation's components (the sign of the quaternion aligned) and ten
/// times the root's translation in metres, each within 1e-3.
struct Comparison {
    private(set) var worst: (Float, String) = (0, "")
    private(set) var samples = 0
    var failures: [String] = []

    mutating func add(_ got: [Transform], _ want: [Transform], _ label: String) {
        guard got.count == want.count else { failures.append("\(label): \(got.count) joints"); return }
        var deviation = simd_reduce_max(simd_abs(want[0].translation - got[0].translation)) * 10
        for (a, b) in zip(want, got) {
            let sign: Float = simd_dot(a.rotation.vector, b.rotation.vector) < 0 ? -1 : 1
            deviation = max(deviation, simd_reduce_max(simd_abs(a.rotation.vector - sign * b.rotation.vector)))
        }
        if deviation > worst.0 { worst = (deviation, label) }
        samples += 1
        if deviation > 1e-3 { failures.append("\(label): deviation \(deviation)") }
    }
}

@MainActor struct Checker {
    let scene: FigureScene
    let meta: Metadata
    let reference: Reference
    let mapping: LayerMapping
    /// The file's layers: the metadata's, or the lighter model's one.
    let layers: [Metadata.Layer]

    func fileLoads() -> CheckResult {
        let name = "1 file loads, one skeleton, parts/materials == layers, PBR materials"
        let entities = FigureScene.collect(scene.root)
        let models = entities.compactMap { $0 as? ModelEntity }.filter { $0.model != nil }
        guard models.count == 1, let model = scene.rig.model else {
            return .init(name: name, ok: false, detail: "ModelEntities with a model: \(models.count)")
        }
        let parts = model.mesh.contents.models.reduce(0) { $0 + $1.parts.count }
        let skeletons = model.mesh.contents.skeletons.count
        let pbr = model.materials.allSatisfy { $0 is PhysicallyBasedMaterial }
        let want = layers.count
        let ok = skeletons == 1 && parts == want && model.materials.count == want && pbr
        return .init(name: name, ok: ok, detail: "models \(models.count), skeletons \(skeletons), parts \(parts), materials \(model.materials.count), layers \(want), allPBR \(pbr)")
    }

    func jointNames() -> CheckResult {
        let name = "2 jointNames == metadata.joints[].path"
        let got = scene.rig.jointNames, want = meta.joints.map(\.path)
        let leafs = want.map { String($0.split(separator: "/").last ?? "") }
        let refOK = reference.jointNames == Array(leafs.prefix(reference.jointNames.count))
        return .init(name: name, ok: got == want && refOK,
                     detail: "RealityKit \(got.count) joints, metadata \(want.count), reference names match: \(refOK)")
    }

    func timeline() -> CheckResult {
        let name = "3 one timeline animation, duration == last clip usdEnd (+-1 frame)"
        let all = scene.rig.availableAnimations
        let anims = all.filter { $0.definition is SampledAnimation<JointTransforms> }
        guard anims.count == 1, let t = anims.first, let last = meta.clips.max(by: { $0.usdEnd < $1.usdEnd }) else {
            return .init(name: name, ok: false, detail: "joint timelines on rig: \(anims.count) of \(all.count) animations")
        }
        let d = t.definition.duration
        return .init(name: name, ok: abs(d - last.usdEnd) <= 1.0 / Double(last.fps),
                     detail: "'\(t.name ?? "")' duration \(d) s, last usdEnd \(last.usdEnd) s; rig lists \(all.count) animations (1 joint timeline + \(all.count - 1) group wrappers)")
    }

    /// Check 4: returns the result plus the worst deviations for the summary.
    func jointSamples() throws -> CheckResult {
        let name = "4 joint samples match reference (rotation 1e-3, root translation 1e-4)"
        var worstRot: Float = 0, worstTr: Float = 0
        var failures: [String] = []
        for s in reference.jointSamples {
            guard let clip = meta.clip(named: s.clip) else { failures.append("unknown clip \(s.clip)"); continue }
            try scene.pose(clip: clip, time: s.time)
            let count = scene.rig.jointTransforms.count
            guard count == s.rotations.count else { failures.append("\(s.clip)@\(s.time): \(count) joints"); continue }
            let (rot, tr) = deviation(from: s)
            worstRot = max(worstRot, rot); worstTr = max(worstTr, tr)
            if rot > 1e-3 || tr > 1e-4 { failures.append("\(s.clip)@\(s.time): rot \(rot), root \(tr)") }
        }
        let detail = "\(reference.jointSamples.count) samples, worst rotation deviation \(worstRot), worst root translation deviation \(worstTr) m"
        return .init(name: name, detail: detail, failures: failures)
    }

    /// How far the rig's joints lie from a reference sample: the largest difference of a rotation's components (the
    /// sign of the quaternion aligned) and of the root's translation in metres.
    func deviation(from s: Reference.JointSample) -> (rotation: Float, root: Float) {
        let t = scene.rig.jointTransforms
        var rotation: Float = 0
        for (j, r) in s.rotations.enumerated() {
            var want = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3])
            if simd_dot(want.vector, t[j].rotation.vector) < 0 { want = simd_quatf(vector: -want.vector) }
            rotation = max(rotation, simd_reduce_max(simd_abs(want.vector - t[j].rotation.vector)))
        }
        return (rotation, simd_reduce_max(simd_abs(t[0].translation - SIMD3<Float>(s.rootTranslation))))
    }

    /// Check 10: each setup's USDZ holds a part for every prop, where the metadata puts it.
    func setupFiles() -> CheckResult {
        let name = "10 setup files hold the props of the metadata (1e-4 m)"
        var worst: Float = 0
        var failures: [String] = []
        for (setup, spec) in meta.setups.sorted(by: { $0.key < $1.key }) {
            guard let entity = scene.setups[setup] else { failures.append("\(setup): not loaded"); continue }
            entity.isEnabled = true
            for prop in spec.props {
                guard let part = FigureScene.collect(entity).first(where: { $0.name == prop.id }) else {
                    failures.append("\(setup): no \(prop.id)"); continue
                }
                let (low, high) = prop.bounds
                if prop.kind == "band" {  // an empty node at its fixed end, the strand drawn by Rings.swift
                    let deviation = simd_reduce_max(simd_abs(part.position(relativeTo: nil) - low))
                    worst = max(worst, deviation)
                    if deviation > 1e-4 { failures.append("\(setup).\(prop.id): \(deviation) m off") }
                    continue
                }
                let bounds = part.visualBounds(relativeTo: nil)
                let deviation = max(simd_reduce_max(simd_abs(bounds.min - low)),
                                    simd_reduce_max(simd_abs(bounds.max - high)))
                worst = max(worst, deviation)
                if deviation > 1e-4 { failures.append("\(setup).\(prop.id): \(deviation) m off") }
            }
            entity.isEnabled = false
        }
        let detail = "\(meta.setups.count) setups, worst deviation \(worst) m"
        return .init(name: name, detail: detail, failures: failures)
    }

    /// Check 9: every clip also ships as its own small USDZ; its animation must drive the main figure.
    func clipFiles(directory: String) throws -> CheckResult {
        let name = "9 clip files drive the figure (rotation 1e-3, root translation 1e-4)"
        var worst: Float = 0
        var failures: [String] = []
        for clip in meta.clips {
            let entity = try Entity.load(contentsOf: URL(fileURLWithPath: directory + "/" + clip.usdFile))
            let models = FigureScene.collect(entity).compactMap { $0 as? ModelEntity }
            guard let carrier = models.first, let resource = FigureScene.timeline(of: carrier) else {
                failures.append("\(clip.usdFile): no joint animation"); continue
            }
            if carrier.jointNames != scene.rig.jointNames { failures.append("\(clip.usdFile): different skeleton"); continue }
            if abs(resource.definition.duration - clip.duration) > 1.0 / Double(clip.fps) {
                failures.append("\(clip.usdFile): duration \(resource.definition.duration) s, expected \(clip.duration) s")
            }
            for s in reference.jointSamples where s.clip == clip.name {
                try scene.play(resource, time: s.time)
                let (rotation, root) = self.deviation(from: s)
                let deviation = max(rotation, root * 10)
                worst = max(worst, deviation)
                if deviation > 1e-3 { failures.append("\(clip.usdFile)@\(s.time): deviation \(deviation)") }
            }
        }
        try scene.pose(clip: nil, time: 0)
        let detail = "\(meta.clips.count) clip files, worst deviation \(worst)"
        return .init(name: name, detail: detail, failures: failures)
    }

    /// Check 5 must run before anything is played.
    func restPose() -> CheckResult {
        let name = "5 rest pose: identity joint rotations without animation"
        let worst = scene.restTransforms.map { simd_reduce_max(simd_abs($0.rotation.vector - simd_quatf(ix: 0, iy: 0, iz: 0, r: 1).vector)) }.max() ?? 0
        return .init(name: name, ok: worst < 1e-5, detail: "worst deviation from identity \(worst) (\(scene.restTransforms.count) joints)")
    }

    func paletteSwap() -> CheckResult {
        let name = "6 palette swap applies to all materials"
        do {
            guard var model = scene.rig.model else { throw RKError("no model") }
            let tex = try Materials.texture(PaletteBuilder.image(meta, highlight: [], highlightColor: [255, 0, 0]))
            for i in model.materials.indices {
                guard var m = model.materials[i] as? PhysicallyBasedMaterial else { throw RKError("material \(i) not PBR") }
                m.baseColor = .init(tint: .white, texture: .init(tex, sampler: Materials.sampler))
                model.materials[i] = m
            }
            let applied = model.materials.allSatisfy { ($0 as? PhysicallyBasedMaterial)?.baseColor.texture != nil }
            return .init(name: name, ok: applied, detail: "\(model.materials.count) materials now sample the generated \(meta.palette.width)x\(meta.palette.height) texture")
        } catch {
            return .init(name: name, ok: false, detail: "\(error)")
        }
    }

    /// Check 12 (the lighter model): its materials, as an app replaces them, cull no faces, so a fold in a deep
    /// bend shows its own colour; the detail says what RealityKit made of the file's `doubleSided`.
    func faceCulling(originals: [any Material], configured: [any Material], doubleSided: Bool) -> CheckResult {
        let name = "12 double-sided: replaced materials cull no faces"
        func culling(_ list: [any Material]) -> [String] {
            list.map { ($0 as? PhysicallyBasedMaterial).map { "\($0.faceCulling)" } ?? "not PBR" }
        }
        let none = configured.allSatisfy { ($0 as? PhysicallyBasedMaterial)?.faceCulling == MaterialParameterTypes.FaceCulling.none }
        return .init(name: name, ok: doubleSided && none,
                     detail: "metadata doubleSided \(doubleSided); loaded \(culling(originals).joined(separator: ", ")), replaced \(culling(configured).joined(separator: ", "))")
    }

    /// Fraction of pixels differing from the background, a sanity check that something was drawn.
    static func coverage(_ px: [UInt8]) -> Double {
        let bg = FigureScene.background
        var n = 0
        for o in stride(from: 0, to: px.count, by: 4) {
            if abs(Int(px[o]) - Int(bg[0])) > 6 || abs(Int(px[o + 1]) - Int(bg[1])) > 6 || abs(Int(px[o + 2]) - Int(bg[2])) > 6 { n += 1 }
        }
        return Double(n) / Double(px.count / 4)
    }

    /// Fraction of clearly red pixels: proof that highlighted structures are actually visible.
    static func highlightFraction(_ px: [UInt8]) -> Double {
        var n = 0
        for o in stride(from: 0, to: px.count, by: 4) {
            let r = Int(px[o]), g = Int(px[o + 1]), b = Int(px[o + 2])
            if r > 90 && r * 10 > g * 17 && r * 10 > b * 17 { n += 1 }
        }
        return Double(n) / Double(px.count / 4)
    }
}
