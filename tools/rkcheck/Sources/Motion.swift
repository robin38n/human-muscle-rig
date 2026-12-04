// Motion files in Swift: the types and functions of docs/INTEGRATION.md ("Motion files", "In Swift"), as an app copies
// them, and checks 13 and 14, which read the examples and a baked file with them and play what they read. Every line
// of the document's Swift there is in this file (tests/test_motion_files.py).
import Foundation
import RealityKit
import simd

// MARK: the recipe

/// A motion file: the examples (`files.motion` of the metadata) or a file of your own.
struct MotionFile: Codable {
    var poses: [String: PoseSpec]?
    var clips: [String: ClipSpec]?
    var setups: [String: SetupSpec]?
    var anchors: [String: AnchorSpec]?         // places of the file's own, beside the metadata's
}

struct PoseSpec: Codable {
    var angles: [String: [String: Double]]?    // degrees by rotation name, by joint, twins or chain
    var chains: [String: [String: [Double]]]?  // degrees for each joint of a chain, bottom to top
    var base: String?
    var setup: String?
    var hold: [String: TargetSpec]?            // by anchor
    var reach: [String]?                       // legs and arms, by thigh and upper arm, that bend to their holds
    var lift: Double?
    var hang: [String]?
    var plumb: Bool?                           // placed by gravity: turned about the axis its hold leaves free
}

struct TargetSpec: Codable {
    var prop: String?    // a prop of the setup, or "floor"
    var at: Double?      // on a cylinder: metres from its middle along its axis
    var face: String?    // of a box: top, bottom, left, right, front or back
    var pin: Bool?       // true: where the anchor was when the hold began
    var anchor: String?  // another place of the same body
}

struct AnchorSpec: Codable {  // as rig/anchors.yaml writes a place: right side for twins, model axes at rest
    var joint: String?
    var at: [Double]?
    var facing: [Double]?
    var region: [String]?
    var within: Double?
}

struct ClipSpec: Codable {
    var keys: [KeySpec]
    var setup: String?
    var loop: Bool?
    var checkAt: [Double]?
}

struct KeySpec: Codable {
    var time: Double
    var pose: String
    var hold: [String: TargetSpec]?
    var reach: [String]?
    var pass: Bool?
    var hop: Double?
    var letGo: [String]?  // let go from this key on; all it holds: the figure flies until a later key holds
    var plumb: Bool?      // placed by gravity; without it, as its pose is
}

struct SetupSpec: Codable {
    var props: [PropSpec]
}

struct PropSpec: Codable {
    var id: String
    var kind: String     // box or cylinder
    var at: [Double]
    var size: [Double]?  // a box: along x, y and z
    var axis: String?    // a cylinder: x, y or z
    var radius: Double?
    var length: Double?
}

/// What `pipeline motion` bakes (baked.json): joint rotations, for an app without a solver.
struct BakedFile: Codable {
    var poses: [String: BakedPose]
    var clips: [BakedClip]
    var setups: [String: SetupSpec]
    var anchors: [String: Place]?     // the file's own places, as the metadata lists anchors
}

struct Place: Codable {               // as `anchors` of the metadata
    var joint: String?
    var offset: [Float]?
    var region: [String]
    var within: Float?
    var facing: [Float]?
}

struct BakedPose: Codable {           // as `poses` of the metadata
    var rotations: [String: [Float]]  // x, y, z, w by joint; a joint not listed stays at rest
    var rootTranslation: [Float]
    var setup: String?
    var hold: [String: HoldTarget]?
}

struct HoldTarget: Codable {          // as in the metadata
    var kind: String                  // plane, line, point, pin or body
    var anchor: String?               // body: the place of the same body it is held on
    var prop: String?
    var point: [Float]?
    var axis: [Float]?                // a line
    var normal: [Float]?              // a plane
    var tilt: Float?                  // on a ring: degrees it leans off its strap (docs/INTEGRATION.md, "Equipment")
    var from: Double?                 // on a ring in a clip: the time from which it moves here (Rings)
}

struct BakedClip: Codable {           // as `clips` of the metadata, with its frames
    var name: String
    var duration: Double
    var fps: Int
    var frames: Int
    var loop: Bool
    var usdFile: String
    var dataFile: String
    var setup: String?
    var holds: [TimedHold]?
    var rotations: [String: [[Float]]]  // by joint, x, y, z, w of each frame; a joint not listed stays at rest
    var rootTranslation: [[Float]]      // of each frame
}

struct TimedHold: Codable {
    var time: Double
    var hold: [String: HoldTarget]
}

/// The joint transforms of a baked pose. `joints`: the names of `joints[]` in the metadata, in their order;
/// `rest`: `rig.jointTransforms` before anything played.
func jointTransforms(of pose: BakedPose, joints: [String], rest: [Transform]) -> [Transform] {
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        if let q = pose.rotations[joint] { transforms[i].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
    }
    transforms[0].translation += SIMD3<Float>(pose.rootTranslation)
    return transforms
}

/// The joint transforms of one frame of a baked clip.
func jointTransforms(of clip: BakedClip, frame: Int, joints: [String], rest: [Transform]) -> [Transform] {
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        if let q = clip.rotations[joint]?[frame] { transforms[i].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
    }
    transforms[0].translation += SIMD3<Float>(clip.rootTranslation[frame])
    return transforms
}

// MARK: checks 13 and 14

/// The examples and a baked file, read as the recipe reads them; `folder` holds the metadata.
struct MotionInput {
    let examples: MotionFile
    let baked: BakedFile

    init(meta: Metadata, folder: URL, bakedURL: URL) throws {
        let decoder = JSONDecoder()
        let examples = try decoder.decode(MotionFile.self, from: Data(contentsOf: folder.appending(path: meta.files.motion)))
        let baked = try decoder.decode(BakedFile.self, from: Data(contentsOf: bakedURL))
        self.examples = examples
        self.baked = baked
    }
}

extension Checker {
    /// Check 13: the examples and the baked file hold what the metadata says: every pose and clip it names, with its
    /// joints and rotations, setup and hold; keys that name poses and run in order of time; a rotation for each frame.
    func motionFiles(_ input: Result<MotionInput, Error>) -> CheckResult {
        let name = "13 motion files decode with Codable and hold the metadata's poses and clips"
        let motion: MotionInput
        do { motion = try input.get() } catch { return .init(name: name, ok: false, detail: "\(error)") }
        let examples = motion.examples, baked = motion.baked
        let poses = examples.poses ?? [:], clips = examples.clips ?? [:], setups = examples.setups ?? [:]
        let dof = Dictionary(uniqueKeysWithValues: meta.joints.map { ($0.name, Set($0.dof.keys)) })
        var failures: [String] = []

        for (pose, spec) in poses.sorted(by: { $0.key < $1.key }) {
            if spec.base != nil || spec.hang != nil || spec.chains != nil { failures.append("\(pose): base, hang or chains") }
            for (joint, angles) in spec.angles ?? [:] {
                guard let names = dof[joint] else { failures.append("\(pose): no joint \(joint)"); continue }
                for rotation in angles.keys where !names.contains(rotation) { failures.append("\(pose): \(joint).\(rotation)") }
            }
            if let setup = spec.setup, setups[setup] == nil { failures.append("\(pose): no setup \(setup)") }
        }
        for (pose, shipped) in meta.poses.sorted(by: { $0.key < $1.key }) {
            guard let spec = poses[pose] else { failures.append("no pose \(pose) in the examples"); continue }
            if spec.setup != shipped.setup { failures.append("\(pose): setup \(spec.setup ?? "none")") }
            if held(spec.hold ?? [:]) != (shipped.hold ?? [:]).mapValues({ $0.kind == "pin" ? "pin" : $0.prop ?? "" }) {
                failures.append("\(pose): another hold")
            }
            guard let bakedPose = baked.poses[pose] else { failures.append("no pose \(pose) baked"); continue }
            failures += differences(bakedPose, shipped).map { "baked \(pose): \($0)" }
        }
        if Set(clips.keys) != Set(meta.clips.map(\.name)) { failures.append("clips \(clips.keys.sorted()) in the examples") }
        if baked.clips.map(\.name) != meta.clips.map(\.name) { failures.append("clips \(baked.clips.map(\.name)) baked") }
        for clip in meta.clips {
            if let spec = clips[clip.name] { failures += differences(spec, clip, poses: poses).map { "\(clip.name): \($0)" } }
            if let frames = baked.clips.first(where: { $0.name == clip.name }) {
                failures += differences(frames, clip, joints: Set(dof.keys)).map { "baked \(clip.name): \($0)" }
            }
        }
        for (setup, spec) in setups.merging(baked.setups, uniquingKeysWith: { a, _ in a }) {
            guard let shipped = meta.setups[setup], shipped.props.count == spec.props.count else {
                failures.append("setup \(setup) is not the metadata's"); continue
            }
            for (prop, other) in zip(spec.props, shipped.props)
            where prop.id != other.id || prop.kind != other.kind || zip(prop.at, other.at).contains(where: { abs(Float($0) - $1) > 1e-6 }) {
                failures.append("setup \(setup): prop \(prop.id)")
            }
        }
        let frames = baked.clips.reduce(0) { $0 + $1.frames }
        let detail = "\(meta.files.motion): \(poses.count) poses, \(clips.count) clips, \(setups.count) setups; "
            + "baked: \(baked.poses.count) poses, \(baked.clips.count) clips of \(frames) frames"
        return .init(name: name, ok: failures.isEmpty,
                     detail: failures.isEmpty ? detail : detail + "; FAIL " + failures.prefix(8).joined(separator: "; "))
    }

    /// Check 14: a baked pose set on the joints with the recipe gives the metadata's pose, and a baked clip's frame
    /// what the file's own animation shows at that time, at each key of the clip that falls on a frame.
    func motionPlayback(_ input: Result<MotionInput, Error>) throws -> CheckResult {
        let name = "14 baked poses and clip frames set on jointTransforms (rotation 1e-3, root translation 1e-4)"
        guard let motion = try? input.get() else { return .init(name: name, ok: false, detail: "motion files not read") }
        let baked = motion.baked, clips = motion.examples.clips ?? [:]
        let rig = scene.rig
        try scene.pose(clip: nil, time: 0)
        let restTransforms = rig.jointTransforms
        let joints = meta.joints.map(\.name)
        var worst: (Float, String) = (0, ""), samples = 0
        var failures: [String] = []

        func compare(_ want: [Transform], _ label: String) {
            let got = rig.jointTransforms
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

        for name in meta.poses.keys.sorted() where baked.poses[name] != nil {
            try scene.pose(named: name)
            let want = rig.jointTransforms
            try scene.pose(clip: nil, time: 0)
            let pose = baked.poses[name]!
            rig.jointTransforms = jointTransforms(of: pose, joints: joints, rest: restTransforms)
            compare(want, "pose \(name)")
        }
        for clip in baked.clips {
            guard let timeline = meta.clip(named: clip.name), let keys = clips[clip.name]?.keys else { continue }
            for key in keys where abs(key.time * Double(clip.fps) - (key.time * Double(clip.fps)).rounded()) < 1e-6 {
                let elapsed = key.time
                try scene.pose(clip: timeline, time: elapsed)
                let want = rig.jointTransforms
                try scene.pose(clip: nil, time: 0)
                let frame = min(Int((elapsed * Double(clip.fps)).rounded()), clip.frames - 1)
                rig.jointTransforms = jointTransforms(of: clip, frame: frame, joints: joints, rest: restTransforms)
                compare(want, "\(clip.name) frame \(frame)")
            }
        }
        try scene.pose(clip: nil, time: 0)
        let detail = "\(samples) poses and frames, worst deviation \(worst.0) (\(worst.1))"
        return .init(name: name, ok: failures.isEmpty && samples > meta.poses.count,
                     detail: failures.isEmpty ? detail : detail + "; FAIL " + failures.prefix(8).joined(separator: "; "))
    }

    /// The anchors a written hold holds, as the metadata names them, each with its prop or "pin".
    private func held(_ hold: [String: TargetSpec]) -> [String: String] {
        var out: [String: String] = [:]
        for (anchor, target) in hold {
            for one in meta.anchors[anchor] != nil ? [anchor] : [anchor + "_r", anchor + "_l"] {
                out[one] = target.pin == true ? "pin" : target.prop ?? ""
            }
        }
        return out
    }

    private func differences(_ pose: BakedPose, _ shipped: Metadata.Pose) -> [String] {
        var out: [String] = []
        if Set(pose.rotations.keys) != Set(shipped.rotations.keys) { out.append("other joints turned") }
        for (joint, q) in pose.rotations where q.count != 4 || abs(simd_length(SIMD4<Float>(q)) - 1) > 1e-5
            || zip(q, shipped.rotations[joint] ?? []).contains(where: { abs($0 - $1) > 1e-6 }) {
            out.append("\(joint) turned otherwise")
        }
        if pose.rootTranslation.count != 3 || zip(pose.rootTranslation, shipped.rootTranslation).contains(where: { abs($0 - $1) > 1e-6 }) {
            out.append("root translation")
        }
        if pose.setup != shipped.setup || Set((pose.hold ?? [:]).keys) != Set((shipped.hold ?? [:]).keys) { out.append("setup or hold") }
        return out
    }

    private func differences(_ spec: ClipSpec, _ clip: Metadata.Clip, poses: [String: PoseSpec]) -> [String] {
        var out: [String] = []
        let times = spec.keys.map(\.time)
        if times.first != 0 || zip(times, times.dropFirst()).contains(where: { $0 >= $1 }) { out.append("keys at \(times) s") }
        if abs((times.last ?? 0) - clip.duration) > 1e-6 { out.append("the last key is not at \(clip.duration) s") }
        for key in spec.keys where poses[key.pose] == nil { out.append("no pose \(key.pose)") }
        if (spec.loop ?? false) != clip.loop || spec.setup != clip.setup { out.append("loop or setup") }
        return out
    }

    private func differences(_ clip: BakedClip, _ shipped: Metadata.Clip, joints: Set<String>) -> [String] {
        var out: [String] = []
        if abs(clip.duration - shipped.duration) > 1e-6 || clip.fps != shipped.fps || clip.frames != shipped.frames
            || clip.loop != shipped.loop || clip.usdFile != shipped.usdFile || clip.dataFile != shipped.dataFile || clip.setup != shipped.setup {
            out.append("not the metadata's clip")
        }
        if clip.frames != Int((clip.duration * Double(clip.fps)).rounded()) + 1 { out.append("\(clip.frames) frames for \(clip.duration) s") }
        if clip.rootTranslation.count != clip.frames || clip.rootTranslation.contains(where: { $0.count != 3 }) {
            out.append("\(clip.rootTranslation.count) root translations")
        }
        for (joint, frames) in clip.rotations.sorted(by: { $0.key < $1.key })
        where !joints.contains(joint) || frames.count != clip.frames || frames.contains(where: { $0.count != 4 }) {
            out.append("\(joint): \(frames.count) rotations")
        }
        let holds = (clip.holds ?? []).map { "\($0.time) \($0.hold.keys.sorted())" }
        if holds != (shipped.holds ?? []).map({ "\($0.time) \($0.hold.keys.sorted())" }) { out.append("other holds") }
        return out
    }
}
