import Foundation
import RealityKit
import simd

func loadClip(at url: URL) throws -> BakedClip {
    let json = try (Data(contentsOf: url) as NSData).decompressed(using: .zlib) as Data
    return try JSONDecoder().decode(BakedClip.self, from: json)
}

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

extension Checker {
    func compactClips(folder: URL) throws -> CheckResult {
        let name = "16 compact clip files decode and play between frames (rotation 1e-3, root translation 1e-4)"
        let rig = scene.rig
        try scene.pose(clip: nil, time: 0)
        let restTransforms = rig.jointTransforms
        let joints = meta.joints.map(\.name)
        var compared = Comparison(), bytes = 0

        for info in meta.clips {
            bytes += (try? Data(contentsOf: folder.appending(path: info.dataFile)).count) ?? 0
            do {
                let clip = try loadClip(at: folder.appending(path: info.dataFile))
                if clip.name != info.name || clip.frames != info.frames || clip.fps != info.fps || clip.loop != info.loop
                    || abs(clip.duration - info.duration) > 1e-6 || clip.usdFile != info.usdFile || clip.dataFile != info.dataFile {
                    compared.failures.append("\(info.dataFile): not the metadata's clip"); continue
                }
                guard clip.whole else { compared.failures.append("\(info.dataFile): not a value for every frame"); continue }
                for s in reference.jointSamples where s.clip == info.name && s.fits(joints.count) {
                    var want = restTransforms
                    for (j, r) in s.rotations.enumerated() { want[j].rotation = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3]) }
                    want[0].translation = SIMD3<Float>(s.rootTranslation)
                    rig.jointTransforms = jointTransforms(of: clip, at: s.time, joints: joints, rest: restTransforms)
                    compared.add(rig.jointTransforms, want, "\(info.name)@\(s.time) reference")
                }
                let entity = try Entity.load(contentsOf: folder.appending(path: info.usdFile))
                guard let carrier = FigureScene.collect(entity).compactMap({ $0 as? ModelEntity }).first,
                      let resource = FigureScene.timeline(of: carrier) else {
                    compared.failures.append("\(info.usdFile): no joint animation"); continue
                }
                let clocks = (0...(2 * (info.frames - 1))).map { Double($0) / Double(2 * info.fps) }
                for (clock, want) in zip(clocks, try scene.played(resource, at: clocks)) {
                    rig.jointTransforms = jointTransforms(of: clip, at: clock, joints: joints, rest: restTransforms)
                    compared.add(rig.jointTransforms, want, "\(info.name)@\(clock)")
                }
            } catch { compared.failures.append("\(info.dataFile): \(error)") }
        }
        try scene.pose(clip: nil, time: 0)
        let detail = "\(meta.clips.count) clips of \(bytes) bytes, \(compared.samples) samples, worst deviation \(compared.worst.0) (\(compared.worst.1))"
        return .init(name: name, detail: detail, failures: compared.failures, judged: compared.samples > 0)
    }
}
