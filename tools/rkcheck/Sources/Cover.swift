// Skin and fat: the blend shapes that give a raised arm what joints alone cannot (docs/INTEGRATION.md "Skin and fat").
import Foundation
import RealityKit
import simd

/// `cover` of the metadata.
struct Cover: Decodable {
    /// How much of a blend shape a pose takes: an entry of `joint`'s rotation as `against` sees it, less that at rest.
    struct Morph: Decodable { let name, joint, against: String; let row, column: Int }
    struct Layer: Decodable { let id: String }
    let layers: [Layer]
    let morphs: [Morph]
}

/// The rotation of a joint in the figure's space: those of the joints above it, then its own.
@MainActor func turn(of joint: String, in rig: ModelEntity) -> simd_float3x3 {
    let path = rig.jointNames.first { $0.hasSuffix("/" + joint) } ?? joint
    var rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    for (name, transform) in zip(rig.jointNames, rig.jointTransforms) where path == name || path.hasPrefix(name + "/") {
        rotation *= transform.rotation
    }
    return simd_float3x3(rotation)
}

/// Gives skin and fat the weights of their blend shapes; after every change of `jointTransforms`.
@MainActor func takeMorphs(_ cover: ModelEntity, _ morphs: [Cover.Morph]) {
    guard var shapes = cover.components[BlendShapeWeightsComponent.self] else { return }
    var weights: [String: Float] = [:]
    for morph in morphs {
        let a = turn(of: morph.against, in: cover), b = turn(of: morph.joint, in: cover)
        weights[morph.name] = dot(a[morph.row], b[morph.column]) - (morph.row == morph.column ? 1 : 0)
    }
    for i in shapes.weightSet.indices {
        shapes.weightSet[i].weights = BlendShapeWeights(shapes.weightSet[i].weightNames.map { weights[$0] ?? 0 })
    }
    cover.components.set(shapes)
}

/// The cover's file and the weights its blend shapes take in the poses of the reference (`reference-cover.json`).
@MainActor enum CoverCheck {
    struct Input: Decodable { let cover: Cover; let joints: [Joint] }
    struct Joint: Decodable { let path: String }
    struct Reference: Decodable {
        struct Sample: Decodable { let clip: String; let time: Double; let rotations: [[Float]]; let morphs: [Float] }
        let jointSamples: [Sample]
    }

    static func run(usdz: String, metadataPath: String, fixtures: String, out: String) throws -> Bool {
        let meta = try loadJSON(Input.self, metadataPath)
        let reference = try loadJSON(Reference.self, fixtures + "/reference-cover.json")
        let root = try Entity.load(contentsOf: URL(fileURLWithPath: usdz))
        let models = FigureScene.collect(root).compactMap { $0 as? ModelEntity }.filter { $0.model != nil }
        guard models.count == 1, let rig = models.first else { throw RKError("\(models.count) models in \(usdz)") }
        let names = meta.cover.morphs.map(\.name)
        let sets = rig.components[BlendShapeWeightsComponent.self]?.weightSet.map(\.weightNames) ?? []
        let parts = rig.model?.mesh.contents.models.reduce(0) { $0 + $1.parts.count } ?? 0
        var checks = [CheckResult(name: "1 file loads with the metadata's joints and layers",
                                  ok: rig.jointNames == meta.joints.map(\.path) && parts == meta.cover.layers.count,
                                  detail: "\(rig.jointNames.count) joints, \(parts) parts"),
                      CheckResult(name: "2 the parts have the blend shapes the metadata lists, or none",
                                  ok: !sets.isEmpty && sets.allSatisfy { $0.sorted() == names.sorted() },
                                  detail: sets.map { "\($0.count)" }.joined(separator: ", ") + " of \(names.count)")]
        var worst: (Float, String) = (0, "")
        for sample in reference.jointSamples {
            var transforms = rig.jointTransforms
            for (j, r) in sample.rotations.enumerated() {
                transforms[j].rotation = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3])
            }
            rig.jointTransforms = transforms
            takeMorphs(rig, meta.cover.morphs)
            for set in rig.components[BlendShapeWeightsComponent.self]?.weightSet ?? .init() {
                for (name, weight) in zip(set.weightNames, set.weights) {
                    let off = names.firstIndex(of: name).map { abs(weight - sample.morphs[$0]) } ?? .infinity
                    if off > worst.0 { worst = (off, "\(sample.clip) at \(sample.time)") }
                }
            }
        }
        checks.append(CheckResult(name: "3 their weights are the pipeline's", ok: worst.0 < 1e-3 && !reference.jointSamples.isEmpty,
                                  detail: "off by at most \(worst.0) \(worst.1) over \(reference.jointSamples.count) poses"))
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        let report = Report(os: ProcessInfo.processInfo.operatingSystemVersionString, camera: "none", layerMapping: "none",
                            checks: checks, shots: [], ok: checks.allSatisfy(\.ok))
        try JSONEncoder().encode(report).write(to: URL(fileURLWithPath: out + "/rkcheck.json"))
        RKCheck.printSummary(report)
        return report.ok
    }
}
