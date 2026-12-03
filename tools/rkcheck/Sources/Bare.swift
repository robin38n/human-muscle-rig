// Check 17: the lighter model without the examples' timeline.
import Foundation
import RealityKit
import simd

extension Checker {
    /// Check 17: the lighter USDZ without the timeline (`variants.lite.files.usdzNoClips`) loads as the one with it does,
    /// holds no joint animation, has the same skeleton, parts, triangles and rest pose, and in the poses an app sets
    /// on the joints itself (a few of the shots' poses) draws the same pixels as the one with the timeline.
    func lightWithoutTimeline(directory: String, shots: [Shots.Shot]) throws -> CheckResult {
        let name = "17 the lighter model without the timeline holds no animation and draws as the one with it"
        guard let file = meta.variants?.lite?.files.usdzNoClips else {
            return .init(name: name, ok: false, detail: "the metadata lists no usdzNoClips")
        }
        let other = try FigureScene(usdz: directory + "/" + file, meta: meta, size: [scene.width, scene.height])
        var failures: [String] = []

        func facts(_ figure: FigureScene) -> String {
            guard let model = figure.rig.model else { return "no model" }
            let parts = model.mesh.contents.models.flatMap { $0.parts }
            let pbr = model.materials.allSatisfy { $0 is PhysicallyBasedMaterial }
            let culling = model.materials.map { ($0 as? PhysicallyBasedMaterial).map { "\($0.faceCulling)" } ?? "not PBR" }
            return "skeletons \(model.mesh.contents.skeletons.count), parts \(parts.count), "
                + "vertices \(parts.map { $0.positions.count }), indices \(parts.map { $0.triangleIndices?.count ?? 0 }), "
                + "materials \(model.materials.count) \(pbr ? "PBR" : "not PBR") \(culling)"
        }
        let (with, without) = (facts(scene), facts(other))
        if with != without { failures.append("not the same model: \(with) against \(without)") }
        if FigureScene.collect(other.root).compactMap({ $0 as? ModelEntity }).filter({ $0.model != nil }).count != 1 {
            failures.append("not one model entity")
        }
        if other.rig.jointNames != scene.rig.jointNames || other.rig.jointNames != meta.joints.map(\.path) {
            failures.append("joint names differ")
        }
        if FigureScene.timeline(of: other.rig) != nil { failures.append("it holds a joint animation") }

        var restDeviation: Float = 0
        for (a, b) in zip(scene.restTransforms, other.restTransforms) {
            restDeviation = max(restDeviation, simd_reduce_max(simd_abs(a.translation - b.translation)),
                                simd_reduce_max(simd_abs(a.rotation.vector - b.rotation.vector)))
        }
        if other.restTransforms.count != scene.restTransforms.count || restDeviation > 1e-6 {
            failures.append("rest pose differs by \(restDeviation)")
        }

        // the poses an app sets on the joints itself, as the shots name them: a few of them, spread over the list
        let posed = shots.filter { $0.pose != nil }
        let chosen = stride(from: 0, to: posed.count, by: max(1, posed.count / 4)).map { posed[$0] }
        var worst = 0.0, covered = 1.0
        for shot in chosen {
            var pixels: [[UInt8]] = []
            for figure in [scene, other] {
                figure.showSetup(shot.setup)
                figure.placeCamera(shot)
                try figure.pose(named: shot.pose ?? "")
                figure.placeEquipment(setup: shot.setup, hold: meta.poses[shot.pose ?? ""]?.hold)
                pixels.append(try figure.renderPixels())
            }
            var differing = 0
            for o in stride(from: 0, to: pixels[0].count, by: 4) {
                if (0..<3).contains(where: { abs(Int(pixels[0][o + $0]) - Int(pixels[1][o + $0])) > 1 }) { differing += 1 }
            }
            let fraction = Double(differing) / Double(pixels[0].count / 4)
            worst = max(worst, fraction)
            covered = min(covered, Checker.coverage(pixels[1]))
            if fraction > 1e-5 { failures.append("\(shot.name): \(differing) pixels differ") }
        }
        for figure in [scene, other] {
            figure.showSetup(nil)
            try figure.pose(clip: nil, time: 0)
        }
        if chosen.isEmpty || covered < 0.02 { failures.append("no shot with a pose that draws the figure") }
        let detail = "\(without); rest pose deviation \(restDeviation); \(chosen.count) poses drawn, "
            + "worst differing pixels \(String(format: "%.4f", worst * 100)) %, least covered \(String(format: "%.1f", covered * 100)) %"
        return .init(name: name, ok: failures.isEmpty, detail: failures.isEmpty ? detail : detail + "; FAIL " + failures.joined(separator: "; "))
    }
}
