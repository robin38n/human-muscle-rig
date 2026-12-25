# Motion files

For anyone who writes poses and clips as data, or reads them in an app: the format of a motion file, and the Swift types that read it and its baked result.

A motion file is JSON, checked by [`schema/motion.schema.json`](../../schema/motion.schema.json). It has up to four sections, `poses`, `clips`, `setups` and `anchors`, each by name (lowercase letters, digits and `_`), and says with `"body": "female"` that it is written on the female body ([The female body](female-body.md)); without, on the male one. A reader ignores keys it does not know.

```json
{
  "poses": {
    "reach": {"angles": {"upper_arm_r": {"flexion": 120}, "forearm_r": {"flexion": 20}, "spine": {"rotation": 3}}},
    "low_hang": {"base": "chin_up_hang", "angles": {"forearm": {"flexion": 30}}}
  },
  "clips": {
    "slow_push_up": {"loop": true, "keys": [
      {"time": 0.0, "pose": "plank"},
      {"time": 0.3, "pose": "push_up_top", "hold": {"flat_palm": {"pin": true}, "ball": {"pin": true}}},
      {"time": 2.5, "pose": "push_up_bottom"},
      {"time": 4.0, "pose": "push_up_top"}
    ]}
  }
}
```

## A pose

It gives `angles`: degrees by rotation name (`dof` of `joints[]`) for a joint (`upper_arm_r`), for both twins of a paired joint at once (`upper_arm`), or for each joint of a chain of `chains` (`spine`). `chains` gives a chain one angle per joint instead, bottom to top: `{"spine": {"flexion": [3, 7, 11, 10, 8]}}` (not for a rotation that `angles` gives the same chain). A joint given twice, by its own name and as a twin or in a chain, adds the angles. `root` turns the whole figure. A pose may also have:

| Entry | Meaning |
|---|---|
| `base` | another pose to start from: each of its entries applies unless this pose has one of the same name; a joint, twins or chain in `angles` or `chains` replaces every rotation the base gives that name. The examples count as written in `rig/motion/`, not as shipped (which spell every joint out): over a twin the base writes, write the same twin (`forearm` over `forearm`) to replace it; a joint written by its own name (`forearm_r`) adds to the twin. |
| `setup` | the equipment it is shown on ([Equipment](equipment.md)) |
| `hold` | what keeps it in place instead of the floor under its lowest point, by anchor (below) |
| `lift` | metres above the floor at which the lowest point rests; not with `hold` |
| `hang` | joints whose limb hangs by gravity: straight down from the joint, swung out until it rests against the body; angles given for such a joint apply on top. Computed by the pipeline only. `[]` lets none hang where the `base` does. |
| `reach` | legs, by their thigh, and arms, by their upper arm (`thigh`, `upper_arm` for both), that bend to their held feet and hands: thigh, shin and foot turn as little as they must for that leg's `heel` and `ball` to be on their targets with the sole flat; upper arm, forearm, its twist and hand for the anchor of that hand to be on its target, the hand keeping its turn as the hold asks ([Limbs that reach](placing.md#limbs-that-reach)). Shown by itself, a pose bends a limb only where its places are held. |
| `step` | `true`: a step of the file's clips, nothing to show by itself |
| `use` | the muscles the pose uses, by role, each with its intensity, as in the metadata ([Roles](roles-and-stretch.md)); an id without `_r` or `_l` stands for both sides. `{}` says that no muscle has to work, as in a stretch one lets go into. A `base` does not hand its own on. |
| `plumb` | `true`: placed by gravity. Placed by its `hold` and its limbs bent, the figure turns as a whole about the one axis the hold leaves it free to turn about (two hands on a bar, or on two rings) until its centre of mass lies in the upright plane through that axis: under it where it lies below as placed, over it where above ([Placed by gravity](placing.md#placed-by-gravity)), so that the root's own turn need not be found by hand. Refused where the hold leaves no turn free (hands and feet), more than one (one hand) or one about an upright axis (the floor). |

## A hold

A hold names anchors of `anchors` (without `_r` or `_l`: both twins) and where each is held. In the form of the metadata ([Equipment](equipment.md#holds)) the targets are:

| Written | In the metadata |
|---|---|
| `{"prop": "floor"}` | `{"kind": "plane", "prop": "floor", "point": [0, 0, 0], "normal": [0, 1, 0]}` |
| `{"pin": true}` | `{"kind": "pin"}`: where the anchor was when the hold began; a pose shown by itself ignores it |
| `{"prop": id}` of a cylinder | `line` through its `at` along its `axis` |
| `{"prop": id, "at": d}` of a cylinder | `point` at `at + d · axis` |
| `{"prop": id}` or `{"prop": id, "face": f}` of a box | `plane` of its top, or of the face `f` (`top`, `bottom`, `left`, `right`, `front`, `back`, as the figure sees them): `normal` out of the box, `point` the middle of the face |
| `{"anchor": name}` | `{"kind": "body", "anchor": name}`: on another place of the same body; without `_r` or `_l`, the twin on the held anchor's side (`{"flat_palm": {"anchor": "instep"}}` holds each hand on the foot of its side). It moves nothing ([Holds](equipment.md#holds)). |
| `{"prop": id}` or `{"prop": id, "swing": [x, z], "tilt": t}` of a ring | `point` where the ring's tube lies when its strap is taut, with `"tilt": t` (0 without): `x` and `z` metres from straight below its `at`, as far from `at` as `2 r cos t + √(L² − 4 r² sin² t)` (`L` its `strap`, `r` its `radius`): `at + (x, −√(reach² − x² − z²), z)`. Held by `palm`, `false_grip` or `palm_heel` of one hand, one hand per ring, `|t| < 90`, and below `at` ([Rings](equipment.md#rings)). |
| `{"prop": id}` of a band | refused: a band holds nothing; its end is its own `anchor` ([A band](equipment.md#a-band)) |

## A clip

A clip has `keys`, each `{"time": seconds, "pose": name}` with options, from 0 s on in order of time; `loop` if it ends in the pose it begins in; `setup` for its equipment; `checkAt`, times worth a close look; `use` as a pose has it, and beside it `effort`, how hard each of these muscles works as the clip goes on ([Over a clip](roles-and-stretch.md#over-a-clip)). The options of a key:

| Option | Meaning |
|---|---|
| `hold` | Applies from this key on. Without it the key takes its pose's hold, else the one before, and an anchor the hold before pins stays pinned. A clip has holds from its first key on or none. Where the clip begins holding (its first key, or the first after a flight), a hold that pins comes after its pose's own hold, which places that frame. Coming down after a flight on pins alone is refused. |
| `letGo` | Anchors held at this key, named as in `hold`, that are let go from this key on while the rest stays held; a later key's hold takes the hand or foot again where it comes down, a limb that reaches bending it onto that hold's target. Not at the last key. In the clip's `holds` the rest begins at the key's time, after the key's own hold where it begins one, so two entries can share a time. How limb and root let go: [Letting go and flying](placing.md#letting-go-and-flying). |
| `reach` | By the same rule as `hold`; `[]` ends it, and a limb it leaves out lets its bend go by the next key as one let go does. The heel and ball of each leg it names need a hold, and each arm one anchor of its hand. |
| `plumb` | The key's frame placed by gravity, as a pose's `plumb` places it; without it the key takes its pose's. From key to key the turn it gives eases as the joints do, and a key that stops without it keeps its own turn. A key passed takes none: `plumb` written with `pass` is refused. |
| `pass` | `true`: the motion goes through this key without stopping ([Clips](poses.md#clips)). |
| `hop` | The height in metres of a jump on the way to this key; not with holds. |

Letting go of all a key holds makes the figure fly (an entry `{}` in `holds`) until a later key takes a hold, which one has to. In the air its centre of mass follows the throw under gravity from where it took off to where it lands, in the time the keys give. A long flight throws high, `g T²/8` above the line between, and a jump onto a bar needs the time short enough that the body still rises at the catch.

## A setup

It lists its props as `setups` in the metadata does: `{"props": [{"id": "bar", "kind": "cylinder", "at": [0, 2.3, 0], "axis": "x", "radius": 0.014, "length": 1.2, "finish": "steel"}]}`, with the words that say how each looks ([How a prop looks](prop-looks.md)).

## Places of your own

`anchors` add to the metadata's anchors, in the form `rig/anchors.yaml` writes them, in the rest pose's model axes (+X the body's left, +Y up, +Z front, metres): `joint` and `at`, a point on the skin that moves with the joint; `facing`, the direction the skin faces out of the body there; `region`, joints (by name, twins or chain) whose surface lies against what holds the place; `within`, the part of the region that close to the point that rests on a plane. On a paired joint (`"joint": "hand"`), or with a point off the body's middle on another joint, the place exists for both sides, `<name>_r` as written and `<name>_l` mirrored. A name may not be one of the metadata's. `{"anchors": {"hip_point": {"joint": "pelvis", "at": [-0.09, 0.05, 0.12], "facing": [0, 0, 1], "region": ["pelvis"], "within": 0.03}}}` with `{"hold": {"flat_palm": {"anchor": "hip_point"}}}` puts each hand on its hip. `placesOf` in `viewer/src/engine/holds.ts` turns them into the metadata's form for the runtime (`Holds.define` adds them; `open` and `playClip` do both), as `anchors.parse` does in the pipeline.

## The examples (verified)

They ship as `human-muscle-rig.motion.json`, named in `files.motion` of the metadata: every pose of `poses`, every clip with the poses its keys name, and the setups they use. Each pose there needs nothing else: no `base`, `chains` or `hang`, and every joint by its own name. The angles of an arm that hangs are those the pipeline found: bend the trunk and such an arm keeps its angles; write `hang` and [bake the file](baking-and-checks.md) to let it hang again. Copy one and change it.

In the reference runtime `Rig.solve` takes a pose's `angles` and `Holds.pose` its `hold`, `reach` and `lift`, which gives the metadata's `rotations` and `rootTranslation` within 0.01° and 0.1 mm. `playClip` in `viewer/src/engine/keys.ts` does the whole of a clip: each key's pose by `Rig.solve`, the frames by `sample`, the holds by `clipFrames`, or the floor with each frame's `lift`.

## In Swift

Verified on macOS 27. These types read any motion file, the examples among them, and the `baked.json` that `pipeline motion` [writes](baking-and-checks.md), with a plain `JSONDecoder`: their decoding is the one Swift synthesizes, without a key strategy. Angles and times are `Double`; rotations and translations are `Float`, as `simd_quatf` and `Transform` take them; `fps` and `frames` are integers. The RealityKit check compiles this code and runs it on every build.

```swift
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
    var use: [String: [String: Double]]?       // the muscles it uses: intensity by structure id, by role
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
    var use: [String: [String: Double]]?  // as a pose's
    var effort: [String: [Double]]?       // how hard each works as the clip goes on: percent at even steps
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
    var finish: String?  // how it looks (Equipment): what it is made of,
    var edge: Double?    // how far its edges are rounded,
    var bend: Double?    // and a bar that turns down into its legs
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
```

Loading and posing, with `meta` the metadata decoded by your own types (`files.motion` and `joints[].name` are all this needs), `folder` the folder that holds it, `rig` the figure's `ModelEntity` and `bakedURL` your baked file:

```swift
let decoder = JSONDecoder()
let examples = try decoder.decode(MotionFile.self, from: Data(contentsOf: folder.appending(path: meta.files.motion)))
let baked = try decoder.decode(BakedFile.self, from: Data(contentsOf: bakedURL))
let restTransforms = rig.jointTransforms                        // before anything played
let joints = meta.joints.map(\.name)                            // in the order of rig.jointNames

let pose = baked.poses[name]!                                   // a pose by its name
rig.jointTransforms = jointTransforms(of: pose, joints: joints, rest: restTransforms)

// a clip of baked.clips: on every update, the frame its clock has reached (elapsed in seconds; wrap it by
// clip.duration for a loop)
let frame = min(Int((elapsed * Double(clip.fps)).rounded()), clip.frames - 1)
rig.jointTransforms = jointTransforms(of: clip, frame: frame, joints: joints, rest: restTransforms)
```

The baked frames are for clips of your own, which have no USDZ in the app, or for an app that sets every frame itself. Turning the named angles of a motion file into joint rotations in Swift is the app's to write: the rules are those of [Poses and clips](poses.md) and [Keeping a figure on its holds](placing.md), the references `Rig.solve`, `Holds` and `playClip` (`viewer/src/engine/`) and `pipeline/pose.py`, and the test the [reference data](testing-a-port.md).
