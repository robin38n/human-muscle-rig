# Testing a port

For anyone who writes the pose rules in another language: a file of inputs and the pipeline's result of each step, so that a difference names the rule it lies in.

The file is `human-muscle-rig.ports.json` (`files.ports` of the metadata); using it needs no pipeline. `viewer/src/engine/port.test.ts` holds the reference runtime to it within 0.01° and 0.1 mm.

| Key | Content |
|---|---|
| `motion` | The input, a [motion file](motion-files.md): the examples that show a rule as they are, resolved, and poses and clips made up for the rest, down to single cases (a pin that a pose shown by itself ignores, straight legs that leave root and limbs to be solved together). No `hang`: the pipeline alone computes it. |
| `poses` | By pose of `motion`: `angles`, the angles of every joint with twins, chains and `base` spelled out; `solved`, the local rotations of the solve, before placement; `turn`, what the placement turns the root by, on top of its rotation; `rotations` and `rootTranslation`, the result as the metadata's `poses` have it, turned and with the limbs that reach bent; `setup` and `hold`, in the metadata's form; `rings`, by ring of the setup, its nodes `ring` (`translation`, `rotation`) and `strap` (`rotation`, `stretch`) as drawn, and `bands`, by band, its ends `from` and `to` and its `radius` as drawn ([Rings](equipment.md#rings), [A band](equipment.md#a-band)). |
| `clips` | By clip of `motion`: `fps` and `frames`; `lift` and `sampled`, each frame's height above the floor and local rotations as sampled from the keys; `holds` and `reach`, the timelines of its holds (in the metadata's form) and of the limbs that reach, from its keys; `plumb`, where gravity places some keys, the keys that stop, each with whether it does; `turns`, `rotations` and `rootTranslation` of each frame, placed. |
| `surfaces` | The rule for the surface points (below): `vertices` by layer, the limbs' parts among them, and `floorStep`, and `points`, how many points the floor rule (`floor`) and each anchor that rests on a plane with its surface take. |
| `limits` | What a body can take ([Limits of a pose](limits.md)). `poses`: by pose of `motion`, at `limit` and for some also at `easy`, what its `angles` lie outside of, in order: the ranges, the rules, the shapes, each with `rule` (its name, `range` or `contact`), `of` (the rotations, or the two shapes) and `by` (degrees, for shapes metres); `{}` for a pose inside. `room`: for some rotations of some poses the lowest and highest angle with the others as the pose has them. |

## Step by step

Rotations are `[x, y, z, w]`; a joint not listed stays at rest. Feed each step the file's value of the step before.

For a pose:

1. Spell out a pose of `motion` and meet `angles` ([Motion files](motion-files.md#a-pose)).
2. Solve `angles` and meet `solved` ([Poses and clips](poses.md)).
3. Place `solved` by `hold`, or on the floor `lift` above it, bend the limbs of its `reach`, turn it by gravity where it has `plumb` and meet `turn`, `rootTranslation` and `rotations` ([Keeping a figure on its holds](placing.md)).
4. Draw the rings and bands of its setup from `rotations`, `rootTranslation` and `hold` and meet `rings` and `bands`.

For a clip:

1. Sample its keys from the key poses' `solved` and `lift` and meet `lift` and `sampled` ([Clips](poses.md#clips)).
2. Place `sampled` by `holds`, `reach` and `plumb`, or on the floor by `lift`, and meet `turns`, `rootTranslation` and `rotations`.

## Surface points

The floor rule and an anchor that rests on a plane with its surface (a region without a point, or a point with `within`) take the lowest of a set of surface points, which the file gives by a rule on the GLB instead of listing them. The face, in files of its own, is not among them. In `human-muscle-rig.glb` count the primitives across all meshes in order (`layers[].index`). Take the first `surfaces.vertices[layer]` vertices of each (the patches' copies follow them), with their `POSITION`, `JOINTS_0` and normalized `WEIGHTS_0`. Use the points in metres at rest, after applying the [bind of that part](shapes.md#where-they-are), with all shapes at zero.

- For the floor, count every `floorStep`-th vertex from zero in the original layer. When a limb has a part of its own, `surfaces.floorRuns[layer]` gives pairs `[here, original]`. At vertex `here` resume counting from `original`. Keep counting by ones until the next pair. Start at zero if there is no pair there. Keep the vertex whenever the count is a multiple of `floorStep`.
- For an anchor take those whose weights on the joints of its `region` add up to more than 0.5. With `within`, keep only those nearer than `within` metres to its point at rest (`position` of its joint plus `offset`).

Their numbers are `surfaces.points`. In a pose of your own, take the same points.

## In Swift

These types read the file with a plain `JSONDecoder` (`MotionFile`, `HoldTarget` and `TimedHold` are those of [Motion files](motion-files.md#in-swift)).

```swift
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
    var floorStep: Int           // every floorStep-th vertex before the layer was split
    var floorRuns: [String: [[Int]]]?  // by part, pairs of indices in the part and in the original layer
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

let ports = try JSONDecoder().decode(PortsFile.self, from: Data(contentsOf: folder.appending(path: meta.files.ports)))
```
