# Limits of a pose

For an app that lets its user pose the figure, or checks poses that come from elsewhere: what a body can take, as data, and where the surface fails within it.

What a body can take is data in the metadata, in three parts: the range of each rotation (`joints[].limits`), what the rotations leave each other (`jointRules`) and how far the body's parts may lie in each other (`contact`). A pose is one that a body can take when it breaks none of them; each is asked by itself, and a rule only ever takes away from the ranges. `limit` is as far as a very flexible person goes, `easy` as far as the joints go by themselves. The numbers and their sources: [ADR 22](../adr/22-pose-space-and-combined-limits.md).

The rig itself stops nothing: a posing interface asks. `Together` in `viewer/src/engine/limits.ts` is the reference runtime (`outside(angles)`: what a pose breaks and by how much; `room(joint, rotation, angles)`: how far one rotation may go with the others as they are); `limits` in the port data tests a port ([Testing a port](testing-a-port.md)).

**Using them:** let a rotation go as far as `room` says and no pose outside arises. A pose that comes from elsewhere and lies outside is shown, and its rotations move only towards the inside.

## The rules

Each entry of `jointRules.rules` has a `name` and holds for the joints it names (one entry for each side, one for each joint of a chain):

| `name` | What it says |
|---|---|
| `hamstrings` | A straight knee holds the thigh back: flexion to 140 (easy 90), 0.75 more for each degree the knee bends |
| `rectus_femoris` | A thigh held back stops the bend of the knee: 1.6 less for each degree |
| `hip_extension` | The thigh goes back 30 (easy 15), and to 55 only where it opens to the side and turns out |
| `hip_abduction` | The leg goes 55 (easy 40) to the side, further with the hip bent (the pelvis tipped forward) or the leg turned out |
| `hip_adduction`, `hip_rotation` | How far the thigh is drawn in and turned, by its flexion |
| `knee_rotation` | A straight knee is locked; it turns to −30 and 40 from a bend of 30 on |
| `calf` | A straight knee holds the foot down: 30 (easy 8) up, 0.7 more for each degree of bend |
| `belly` | The thigh stops at the belly at 145, earlier with a rounded trunk, later beside it |
| `arm_lift`, `arm_turn` | How far the arm goes in each direction, and how far it turns there |
| `triceps` | A raised arm holds the elbow back |
| `blade_up`, `blade_shrug`, `blade_forward` | The shoulder blade under a raised arm: its own turn and the rhythm's together within 60, no pulling down, no pushing forward |
| `shoulder_shrug` | The blade gliding up and the shoulder drawn up share one way: 30 (easy 15) together |
| `wrist`, `fist`, `fingers_back` | The wrist's two bends share an oval; closed fingers take away its flexion, a wrist bent back the fingers' way back |
| `spine_turn`, `neck_turn` | Side bend and turn of each joint share an oval, which shrinks as trunk or neck bend |

A rule has `parts`. A part has `of`, a sum of named rotations (`{"thigh_r.flexion": 1}`: the angle times its weight, summed), and up to two ends, `min` and `max`. An end is a list of tables whose values add up. A table gives `limit` and, where the rule has one, `easy`, read off by the sums in `by` at the entries of `at`: with no `by` the value itself; with one, straight lines between the entries, the first and the last value beyond them; with two (`arm_turn`), rows by the first and columns by the second.

- One part: the sum lies between its ends. With `until`, the rule is not asked once the sum has reached it (an arm straight up points nowhere to the side). With `period`, the sum is taken round the circle, at the turn nearest to the middle of its ends.
- Several parts share an oval: each value over the end on its side of 0, squared, adds up to 1 at most.

## The arm's own angles

An arm's four rotations give the same position in many ways, so the rules take it by where it points: `upper_arm_r.lift`, `.plane`, `.turn` and `.rhythm` in `of` and `by`, in degrees. `jointRules.arms` has two unit vectors for each upper arm in the rest pose: `bone`, along the arm, and `fore`, where the forearm points when the elbow bends 90. Turn both by the arm's named rotations (`q` of [Named angles](poses.md#named-angles), before the shoulder rhythm: the direction against the chest) to `u` and `f`; for the left arm change the sign of their `x`. Then

```
lift  = acos(-u.y)                              0 hanging, 90 level, 180 overhead
plane = atan2(u.z, -u.x)                        0 out to the side, 90 forward, -90 behind, 135 across the chest
h     = normalize(u.z, 0, -u.x)                 level, square to the arm; (0, 0, 1) and plane 0 where the arm hangs straight down or stands straight up
turn  = atan2(dot(f, cross(u, h)), dot(f, h))   0 with the bent forearm level, outward positive
rhythm                                          what the shoulder rhythm turns the blade up (poses.md, Shoulder rhythm)
```

## Contact

`contact.shapes` are capsules: a line between two `ends` (rest pose, model space) with a `radius`, carried by a `joint`. `contact.pairs` lists which of them are asked and how many metres (`overlap`) two may lie in each other: the sum of their radii less the distance between their lines. They are fitted to each body so that the overlap is how deep the limb lies in it, to about 1 cm for the arm and 2 for the palm and the thigh, and a posing interface can let a hand slide along the body by them. What is not listed is not asked: neighbours along a limb or the trunk, the upper arm against the chest's middle, the thigh against the pelvis. How deep a limb lies in the surface itself only the pipeline measures ("limbs out of the trunk").

## What the surface does not hold

Within the limits a pose can still show a fold or lose the volume of a muscle. These places are known; the decisions named have the numbers.

| Where | What shows | ADR |
|---|---|---|
| Arm at the far corners | The upper trapezius loses its volume with the blade alone turned up by 45 and more, as no body has it with the arm low, the posterior deltoid with the arm far behind, drawn in and turned out, the front of the deltoid, unseen, with the arm laid across the chest; an arm across the chest with the blade turned as well sinks into the breast muscle, by up to 45 mm, on the female body 54. | [22](../adr/22-pose-space-and-combined-limits.md), [35](../adr/35-shoulder-range-corners.md) |
| Arms hanging beside a bent trunk | Arms at rest follow the chest into the hip as the trunk bends to the side, past 20° over the chain by more than 12 mm; `hang` lets them rest on the flank. | [22](../adr/22-pose-space-and-combined-limits.md) |
| Arm out to the side and back | From a V overhead round the side to behind the back a clip holds. Over the top instead (`flexion` from 170 through 180 to -125, the arms 30° out) the stretch jumps between two frames at the top, where the shoulder has turned nearly half round from rest. | [35](../adr/35-shoulder-range-corners.md), [38](../adr/38-shoulder-extension-behind-the-body.md) |
| Arm behind the body | At `flexion` -130 the front of the deltoid folds and the tip of the coracoid shows beside the collarbone; from -40 to -100 a spot of supraspinatus, 1 cm wide, shows at the front of the female shoulder. With the skin on both look right. | [38](../adr/38-shoulder-extension-behind-the-body.md) |
| Hip bent deep and turned in | Tensor fasciae latae goes with the iliotibial tract and loses volume towards that corner. | [31](../adr/31-knee-fold-hip-crease-and-hip-internal-rotation.md), [39](../adr/39-wrist-extension-to-115-degrees-and-hip-ranges.md) |
| Knee bent all the way | The calf lies in the back of the thigh at 160°: neighbours along a limb are not asked for contact. | [31](../adr/31-knee-fold-hip-crease-and-hip-internal-rotation.md) |
| Deep bends | The crease of the hip, the fold where the calf is handed from thigh to shin, the armpit and the ribs under the shoulder blade fold tissue no view shows. Hanging with both hips bent 125° and the knees at 145°, thighs and collarbone show through. | [9](../adr/09-shoulder-weights-and-body.md), [17](../adr/17-reach-solving-and-stance-check.md), [25](../adr/25-hip-crease-fold.md), [31](../adr/31-knee-fold-hip-crease-and-hip-internal-rotation.md) |
| Several limbs at once | Two arms and two legs each at the worst corner of their ranges fail together although each passes alone. | [22](../adr/22-pose-space-and-combined-limits.md) |
| Reaching and holds | A limb that cannot reach its held place says so: the pipeline stops and names the limb, the place and the pose or clip frame (more than 5 mm off, or 3° off the turn it keeps), and `Holds.pose`, `clipFrames` throw the same. A hand on a line keeps its angle to it and may roll; the palm is as flat as the pose lays it. | [17](../adr/17-reach-solving-and-stance-check.md), [27](../adr/27-arm-reach-solver.md) |
| Hands on a bar | In a narrow grip the elbows do not come high above the bar: with the palms 40 cm apart and the bar 15 cm below the shoulders they stop 11 to 14 cm above it, by the arm's reach. The fingers do not wrap over the bar in the false grip, as the palm is one bone. | [30](../adr/30-hands-on-a-bar.md), [38](../adr/38-shoulder-extension-behind-the-body.md), [39](../adr/39-wrist-extension-to-115-degrees-and-hip-ranges.md) |
| Not judged | A limb crossing another; fingers and thumb over their whole range. | [20](../adr/20-balance.md), [28](../adr/28-skin-anchors-and-limb-on-limb-holds.md) |
