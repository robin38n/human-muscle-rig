// Compact clip files in Swift: the code of docs/INTEGRATION.md ("Compact clip files") as an app copies it, and check 16,
// which plays what it reads. Every line of the document's Swift there is in this file (tests/test_compact.py).
import Foundation
import RealityKit
import simd

// MARK: the recipe

/// A compact clip file (`dataFile` of a clip): raw DEFLATE (RFC 1951) of JSON in the form of `BakedClip`.
func loadClip(at url: URL) throws -> BakedClip {
    let json = try (Data(contentsOf: url) as NSData).decompressed(using: .zlib) as Data
    return try JSONDecoder().decode(BakedClip.self, from: json)
}

/// The joint transforms of a baked clip at `time` seconds, between two frames by slerp.
func jointTransforms(of clip: BakedClip, at time: Double, joints: [String], rest: [Transform]) -> [Transform] {
    let position = min(max(time, 0), clip.duration) * Double(clip.fps)
    let frame = min(Int(position), clip.frames - 1), next = min(frame + 1, clip.frames - 1)
    let t = Float(position - Double(frame))
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        guard let q = clip.rotations[joint] else { continue }
        let a = simd_quatf(ix: q[frame][0], iy: q[frame][1], iz: q[frame][2], r: q[frame][3])
        let b = simd_quatf(ix: q[next][0], iy: q[next][1], iz: q[next][2], r: q[next][3])
        transforms[i].rotation = simd_slerp(a, b, t)
    }
    let from = SIMD3<Float>(clip.rootTranslation[frame]), to = SIMD3<Float>(clip.rootTranslation[next])
    transforms[0].translation += from + (to - from) * t
    return transforms
}

// MARK: check 16

extension Checker {
    /// Check 16: every clip's compact file decodes with the recipe and, set on the joints at the frames' times and half way
    /// between two frames, gives what the clip's own USDZ animation shows there, and what the reference samples say.
    func compactClips(folder: URL) throws -> CheckResult {
        let name = "16 compact clip files decode and play between frames (rotation 1e-3, root translation 1e-4)"
        let rig = scene.rig
        try scene.pose(clip: nil, time: 0)
        let restTransforms = rig.jointTransforms
        let joints = meta.joints.map(\.name)
        var worst: (Float, String) = (0, ""), samples = 0, bytes = 0
        var failures: [String] = []

        func compare(_ want: [Transform], _ label: String) {
            let got = rig.jointTransforms
            var deviation = simd_reduce_max(simd_abs(want[0].translation - got[0].translation)) * 10
            for (a, b) in zip(want, got) {
                let sign: Float = simd_dot(a.rotation.vector, b.rotation.vector) < 0 ? -1 : 1
                deviation = max(deviation, simd_reduce_max(simd_abs(a.rotation.vector - sign * b.rotation.vector)))
            }
            if deviation > worst.0 { worst = (deviation, label) }
            samples += 1
            if deviation > 1e-3 { failures.append("\(label): deviation \(deviation)") }
        }

        for info in meta.clips {
            bytes += (try? Data(contentsOf: folder.appending(path: info.dataFile)).count) ?? 0
            do {
                let clip = try loadClip(at: folder.appending(path: info.dataFile))
                if clip.name != info.name || clip.frames != info.frames || clip.fps != info.fps || clip.loop != info.loop
                    || abs(clip.duration - info.duration) > 1e-6 || clip.usdFile != info.usdFile || clip.dataFile != info.dataFile {
                    failures.append("\(info.dataFile): not the metadata's clip"); continue
                }
                // what the pipeline sampled, at its times
                for s in reference.jointSamples where s.clip == info.name {
                    var want = restTransforms
                    for (j, r) in s.rotations.enumerated() { want[j].rotation = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3]) }
                    want[0].translation = SIMD3<Float>(s.rootTranslation)
                    rig.jointTransforms = jointTransforms(of: clip, at: s.time, joints: joints, rest: restTransforms)
                    compare(want, "\(info.name)@\(s.time) reference")
                }
                // the clip's own USDZ animation, at every frame and half way between two
                let entity = try Entity.load(contentsOf: folder.appending(path: info.usdFile))
                guard let carrier = FigureScene.collect(entity).compactMap({ $0 as? ModelEntity }).first,
                      let resource = FigureScene.timeline(of: carrier) else {
                    failures.append("\(info.usdFile): no joint animation"); continue
                }
                for step in 0...(2 * (info.frames - 1)) {
                    let clock = Double(step) / Double(2 * info.fps)
                    try scene.play(resource, time: clock)
                    let want = rig.jointTransforms
                    try scene.pose(clip: nil, time: 0)
                    rig.jointTransforms = jointTransforms(of: clip, at: clock, joints: joints, rest: restTransforms)
                    compare(want, "\(info.name)@\(clock)")
                }
            } catch { failures.append("\(info.dataFile): \(error)") }
        }
        try scene.pose(clip: nil, time: 0)
        let detail = "\(meta.clips.count) clips of \(bytes) bytes, \(samples) samples, worst deviation \(worst.0) (\(worst.1))"
        return .init(name: name, ok: failures.isEmpty && samples > 0,
                     detail: failures.isEmpty ? detail : detail + "; FAIL " + failures.prefix(8).joined(separator: "; "))
    }
}
