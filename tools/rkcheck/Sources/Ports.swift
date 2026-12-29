import Foundation
import simd

struct PortsFile: Codable {
    var motion: MotionFile
    var surfaces: PortSurfaces
    var poses: [String: PortPose]
    var clips: [String: PortClip]
    var limits: PortLimits
}

struct PortSurfaces: Codable {
    var vertices: [String: Int]  // by layer: its first vertices in the GLB, those before the patches' copies
    var floorStep: Int           // every floorStep-th vertex before the layer was split
    var floorRuns: [String: [[Int]]]?  // by part, pairs of indices in the part and in the original layer
    var points: [String: Int]    // how many points the floor rule ("floor") and each anchor resting with a surface take
}

struct PortPose: Codable {
    var angles: [String: [String: Double]]
    var solved: [String: [Float]]
    var turn: [Float]
    var rotations: [String: [Float]]
    var rootTranslation: [Float]
    var setup: String?
    var hold: [String: HoldTarget]?
    var rings: [String: PortRing]?
    var bands: [String: PortBand]?
}

struct PortRing: Codable {
    struct Part: Codable {
        var translation: [Float]?
        var rotation: [Float]
        var stretch: Double?
    }
    var ring: Part
    var strap: Part
}

struct PortBand: Codable {
    var from: [Float]
    var to: [Float]
    var radius: Float
}

struct PortClip: Codable {
    var fps: Int
    var frames: Int
    var lift: [Double]
    var sampled: [String: [[Float]]]
    var setup: String?
    var holds: [TimedHold]?
    var reach: [TimedReach]?
    var plumb: [TimedPlumb]?
    var turns: [[Float]]
    var rotations: [String: [[Float]]]
    var rootTranslation: [[Float]]
}

struct TimedReach: Codable {
    var time: Double
    var reach: [String]
}

struct PortLimits: Codable {
    var poses: [String: [String: [PortBreach]]]
    var room: [PortRoom]
}

struct PortBreach: Codable {
    var rule: String
    var of: [String]
    var by: Double
}

struct PortRoom: Codable {
    var pose: String
    var joint: String
    var rotation: String
    var limit: [Double]
    var easy: [Double]
}

struct TimedPlumb: Codable {
    var time: Double
    var plumb: Bool
}

extension Checker {
    func ringsMet(_ rings: [String: PortRing], props: [Metadata.Setup.Prop], case values: PortPose, label: String) -> [String] {
        let local = jointTransforms(of: BakedPose(rotations: values.rotations, rootTranslation: values.rootTranslation),
                                    joints: meta.joints.map(\.name), rest: scene.restTransforms)
        let drawn = ringParts(meta, props: props, hold: values.hold, world: jointWorld(meta, local))
        var failures: [String] = []
        for (id, reference) in rings {
            guard let parts = drawn[id] else { failures.append("\(label): no ring \(id)"); continue }
            let angleByChord = { (q: simd_quatf, r: [Float]) in
                let apart = min(simd_length(q.vector - SIMD4<Float>(r)), simd_length(q.vector + SIMD4<Float>(r)))
                return 2 * asin(min(1, apart / 2))
            }
            let off = [simd_length(parts.ring.translation - SIMD3<Float>(reference.ring.translation ?? [0, 0, 0])),
                       angleByChord(parts.ring.rotation, reference.ring.rotation),
                       angleByChord(parts.strap.rotation, reference.strap.rotation),
                       abs(parts.strap.scale.y - Float(reference.strap.stretch ?? 1))]
            if off.contains(where: { $0 > 1e-4 }) { failures.append("\(label): \(id) drawn \(off.max()!) off") }
        }
        return failures
    }
}

extension Checker {
    func bandsMet(_ bands: [String: PortBand], props: [Metadata.Setup.Prop], case values: PortPose, label: String) -> [String] {
        let local = jointTransforms(of: BakedPose(rotations: values.rotations, rootTranslation: values.rootTranslation),
                                    joints: meta.joints.map(\.name), rest: scene.restTransforms)
        let drawn = bandParts(meta, props: props, world: jointWorld(meta, local))
        var failures: [String] = []
        for (id, reference) in bands {
            guard let parts = drawn[id], let prop = props.first(where: { $0.id == id }),
                  let strand = parts.strand, let radius = prop.radius else { failures.append("\(label): no band \(id) drawn"); continue }
            let off = [simd_length(parts.end - SIMD3<Float>(reference.to)), simd_length(SIMD3<Float>(prop.at) - SIMD3<Float>(reference.from)),
                       abs(radius * strand.scale.x - reference.radius),
                       simd_length(SIMD3<Float>(prop.at) + strand.translation * 2 - parts.end)]
            if off.contains(where: { $0 > 1e-4 }) { failures.append("\(label): \(id) drawn \(off.max()!) off") }
        }
        return failures
    }
}

struct PortsMetadata: Decodable {
    struct Files: Decodable { let ports: String }
    let files: Files
}

struct PortsEquipment: Decodable {
    struct Setup: Decodable { let props: [Metadata.Setup.Prop] }
    struct Motion: Decodable { let setups: [String: Setup] }
    let motion: Motion
}

struct PortsInput {
    let ports: PortsFile
    let props: [String: [Metadata.Setup.Prop]]

    init(folder: URL, metadataPath: String) throws {
        let meta = try loadJSON(PortsMetadata.self, metadataPath)
        let ports = try JSONDecoder().decode(PortsFile.self, from: Data(contentsOf: folder.appending(path: meta.files.ports)))
        self.ports = ports
        let equipment = try JSONDecoder().decode(PortsEquipment.self, from: Data(contentsOf: folder.appending(path: meta.files.ports)))
        props = equipment.motion.setups.mapValues(\.props)
    }
}

extension Checker {
    func portsFile(_ input: Result<PortsInput, Error>) -> CheckResult {
        let name = "15 reference data for ports decodes with Codable and names the metadata's joints"
        let read: PortsInput
        do { read = try input.get() } catch { return .init(name: name, ok: false, detail: "\(error)") }
        let ports = read.ports
        let dof = Dictionary(uniqueKeysWithValues: meta.joints.map { ($0.name, Set($0.dof.keys)) })
        var failures: [String] = []

        func rotations(_ listed: [String: [Float]], _ label: String) {
            for (joint, q) in listed where dof[joint] == nil || q.count != 4 || abs(simd_length(SIMD4<Float>(q)) - 1) > 1e-5 {
                failures.append("\(label): \(joint)")
            }
        }
        func anchors(_ hold: [String: HoldTarget]?, _ label: String) {
            for anchor in (hold ?? [:]).keys where meta.anchors[anchor] == nil { failures.append("\(label): no anchor \(anchor)") }
        }

        if Set(ports.poses.keys) != Set((ports.motion.poses ?? [:]).keys) { failures.append("poses \(ports.poses.keys.sorted())") }
        for (pose, values) in ports.poses.sorted(by: { $0.key < $1.key }) {
            for (joint, angles) in values.angles where !Set(angles.keys).isSubset(of: dof[joint] ?? []) {
                failures.append("\(pose): angles of \(joint)")
            }
            rotations(values.solved, "\(pose) solved")
            rotations(values.rotations, "\(pose) rotations")
            rotations(["root": values.turn], "\(pose) turn")
            if values.rootTranslation.count != 3 { failures.append("\(pose): root translation") }
            anchors(values.hold, pose)
            let on = values.setup.flatMap { read.props[$0] } ?? []
            if let rings = values.rings { failures += ringsMet(rings, props: on, case: values, label: pose) }
            if let bands = values.bands { failures += bandsMet(bands, props: on, case: values, label: pose) }
        }
        let keyed = ports.motion.clips ?? [:]
        if Set(ports.clips.keys) != Set(keyed.keys) { failures.append("clips \(ports.clips.keys.sorted())") }
        for (clip, values) in ports.clips.sorted(by: { $0.key < $1.key }) {
            let duration = keyed[clip]?.keys.last?.time ?? 0
            if values.frames != Int((duration * Double(values.fps)).rounded()) + 1 { failures.append("\(clip): \(values.frames) frames") }
            let counts = [values.lift.count, values.turns.count, values.rootTranslation.count]
                + values.sampled.values.map(\.count) + values.rotations.values.map(\.count)
            if counts.contains(where: { $0 != values.frames }) { failures.append("\(clip): not a value for every frame") }
            for f in 0..<values.frames {
                rotations(values.sampled.compactMapValues { $0.indices.contains(f) ? $0[f] : nil }, "\(clip) frame \(f) sampled")
                rotations(values.rotations.compactMapValues { $0.indices.contains(f) ? $0[f] : nil }, "\(clip) frame \(f)")
                if values.turns.indices.contains(f) { rotations(["root": values.turns[f]], "\(clip) frame \(f) turn") }
            }
            for hold in values.holds ?? [] { anchors(hold.hold, clip) }
            for entry in values.reach ?? [] where entry.reach.contains(where: { dof[$0] == nil }) { failures.append("\(clip): reach") }
        }
        if Set(ports.surfaces.vertices.keys) != Set(meta.layers.map(\.id)) { failures.append("surfaces: layers") }
        for anchor in ports.surfaces.points.keys where anchor != "floor" && meta.anchors[anchor] == nil {
            failures.append("surfaces: no anchor \(anchor)")
        }
        let frames = ports.clips.values.reduce(0) { $0 + $1.frames }
        let detail = "\(ports.poses.count) poses, \(ports.clips.count) clips of \(frames) frames, "
            + "\(ports.surfaces.points.count) surfaces"
        return .init(name: name, detail: detail, failures: failures)
    }
}
