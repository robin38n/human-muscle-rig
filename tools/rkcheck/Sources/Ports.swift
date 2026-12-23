// Reference data for ports in Swift: the types of docs/INTEGRATION.md ("Testing a port") that read
// human-muscle-rig.ports.json with a plain JSONDecoder, and check 15, which reads the file with them. Every line of the
// document's Swift there is in this file (tests/test_docs_refs.py). MotionFile, HoldTarget and TimedHold are Motion.swift's.
import Foundation
import simd

// MARK: the recipe

/// Reference data for ports of the pose rules (`files.ports` of the metadata): a motion file and what the pipeline
/// makes of it, step by step.
struct PortsFile: Codable {
    var motion: MotionFile         // the input: poses and clips that use every rule
    var surfaces: PortSurfaces
    var poses: [String: PortPose]  // by pose of `motion`
    var clips: [String: PortClip]  // by clip of `motion`
    var limits: PortLimits         // what its poses lie outside of ("Limits of a pose")
}

struct PortSurfaces: Codable {
    var vertices: [String: Int]  // by layer: its first vertices in the GLB, those before the patches' copies
    var floorStep: Int           // the floor rule takes every floorStep-th of them, from the first
    var points: [String: Int]    // how many points the floor rule ("floor") and each anchor resting with a surface take
}

struct PortPose: Codable {
    var angles: [String: [String: Double]]  // by joint: twins, chains and base spelled out
    var solved: [String: [Float]]           // local rotations after the solve; a joint not listed stays at rest
    var turn: [Float]                       // the placement's turn, on top of the root's rotation
    var rotations: [String: [Float]]        // the result, as `poses` of the metadata: turned, the limbs that reach bent
    var rootTranslation: [Float]
    var setup: String?
    var hold: [String: HoldTarget]?         // as in the metadata
    var rings: [String: PortRing]?          // by ring of the setup: its nodes as drawn ("Equipment")
    var bands: [String: PortBand]?          // by band of the setup: its ends and radius as drawn ("Equipment")
}

struct PortRing: Codable {
    struct Part: Codable {
        var translation: [Float]?  // from the ring's node, at the prop's `at`; the strap's is none
        var rotation: [Float]      // x, y, z, w
        var stretch: Double?       // the strap's along its length
    }
    var ring: Part
    var strap: Part
}

struct PortBand: Codable {
    var from: [Float]    // its `at`
    var to: [Float]      // its anchor's point
    var radius: Float    // thinned as it stretches
}

struct PortClip: Codable {
    var fps: Int
    var frames: Int
    var lift: [Double]                  // metres above the floor, of each frame (lift and hop)
    var sampled: [String: [[Float]]]    // by joint, each frame as sampled from the keys
    var setup: String?
    var holds: [TimedHold]?
    var reach: [TimedReach]?
    var plumb: [TimedPlumb]?            // the keys that stop, where gravity places some
    var turns: [[Float]]                // of each frame
    var rotations: [String: [[Float]]]  // by joint, each frame placed
    var rootTranslation: [[Float]]      // of each frame
}

struct TimedReach: Codable {
    var time: Double
    var reach: [String]  // thigh and upper arm joints of the limbs that reach, from `time` on
}

struct PortLimits: Codable {
    var poses: [String: [String: [PortBreach]]]  // by pose of `motion` and level (`limit`, `easy`): what it lies outside of
    var room: [PortRoom]
}

struct PortBreach: Codable {
    var rule: String  // the name of a rule, "range" or "contact"
    var of: [String]  // the rotations it is about, or the two shapes
    var by: Double    // how far outside: degrees, for shapes metres
}

struct PortRoom: Codable {
    var pose: String
    var joint: String
    var rotation: String
    var limit: [Double]  // the lowest and the highest angle with the others as the pose has them
    var easy: [Double]
}

struct TimedPlumb: Codable {
    var time: Double
    var plumb: Bool      // whether gravity places the key that stops at `time`
}

// MARK: check 15

extension Checker {
    /// The rings of a case drawn by Rings.swift from the case's rotations, against the reference (1e-4).
    func ringsMet(_ rings: [String: PortRing], props: [Metadata.Setup.Prop], case values: PortPose, label: String) -> [String] {
        var local = scene.restTransforms
        for (j, joint) in meta.joints.enumerated() {
            if let q = values.rotations[joint.name] { local[j].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
        }
        local[0].translation += SIMD3<Float>(values.rootTranslation)
        let drawn = ringParts(meta, props: props, hold: values.hold, world: jointWorld(meta, local))
        var failures: [String] = []
        for (id, reference) in rings {
            guard let parts = drawn[id] else { failures.append("\(label): no ring \(id)"); continue }
            // half the turn between them by their distance: next to 1 a Float's acos knows no angle under 5e-4
            let turned = { (q: simd_quatf, r: [Float]) in
                let apart = min(simd_length(q.vector - SIMD4<Float>(r)), simd_length(q.vector + SIMD4<Float>(r)))
                return 2 * asin(min(1, apart / 2))
            }
            let off = [simd_length(parts.ring.translation - SIMD3<Float>(reference.ring.translation ?? [0, 0, 0])),
                       turned(parts.ring.rotation, reference.ring.rotation), turned(parts.strap.rotation, reference.strap.rotation),
                       abs(parts.strap.scale.y - Float(reference.strap.stretch ?? 1))]
            if off.contains(where: { $0 > 1e-4 }) { failures.append("\(label): \(id) drawn \(off.max()!) off") }
        }
        return failures
    }
}

extension Checker {
    /// The bands of a case drawn by Rings.swift from the case's rotations, against the reference (1e-4).
    func bandsMet(_ bands: [String: PortBand], props: [Metadata.Setup.Prop], case values: PortPose, label: String) -> [String] {
        var local = scene.restTransforms
        for (j, joint) in meta.joints.enumerated() {
            if let q = values.rotations[joint.name] { local[j].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
        }
        local[0].translation += SIMD3<Float>(values.rootTranslation)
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

/// `files.ports` of the metadata, which Contract.swift's types leave out.
struct PortsMetadata: Decodable {
    struct Files: Decodable { let ports: String }
    let files: Files
}

/// The equipment of the reference data's motion file, some of it made up for it, in the metadata's types.
struct PortsEquipment: Decodable {
    struct Setup: Decodable { let props: [Metadata.Setup.Prop] }
    struct Motion: Decodable { let setups: [String: Setup] }
    let motion: Motion
}

/// The reference data, read as the recipe reads it; `folder` holds the metadata.
struct PortsInput {
    let ports: PortsFile
    let props: [String: [Metadata.Setup.Prop]]  // by setup of its motion file

    init(folder: URL, metadataPath: String) throws {
        let meta = try loadJSON(PortsMetadata.self, metadataPath)
        let ports = try JSONDecoder().decode(PortsFile.self, from: Data(contentsOf: folder.appending(path: meta.files.ports)))
        self.ports = ports
        let equipment = try JSONDecoder().decode(PortsEquipment.self, from: Data(contentsOf: folder.appending(path: meta.files.ports)))
        props = equipment.motion.setups.mapValues(\.props)
    }
}

extension Checker {
    /// Check 15: the reference data for ports decodes with the recipe's types and names what the metadata has: a case
    /// for every pose and clip of its motion file, joints and rotations of `joints[].dof`, unit rotations, a value for
    /// every frame, the metadata's anchors and layers.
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
        let contactLayers = meta.layers.filter { $0.cover != true }.map(\.id)
        if Set(ports.surfaces.vertices.keys) != Set(contactLayers) { failures.append("surfaces: layers") }
        for anchor in ports.surfaces.points.keys where anchor != "floor" && meta.anchors[anchor] == nil {
            failures.append("surfaces: no anchor \(anchor)")
        }
        let frames = ports.clips.values.reduce(0) { $0 + $1.frames }
        let detail = "\(ports.poses.count) poses, \(ports.clips.count) clips of \(frames) frames, "
            + "\(ports.surfaces.points.count) surfaces"
        return .init(name: name, ok: failures.isEmpty,
                     detail: failures.isEmpty ? detail : detail + "; FAIL " + failures.prefix(8).joined(separator: "; "))
    }
}
