# Limits of a pose

For an app that lets its user pose the figure, or checks poses that come from elsewhere: what a body can take, as data.

What a body can take is data in the metadata, in three parts: the range of each rotation (`joints[].limits`), what the rotations leave each other (`jointRules`) and how far the body's parts may lie in each other (`contact`). A pose is one that a body can take when it breaks none of them; each is asked by itself, and a rule only ever takes away from the ranges. `limit` is as far as a very flexible person goes, `easy` as far as an untrained one does. They count from the rest pose, as the angles of a pose do; where a joint is bent there already, `rest` says by how much, so that the angle between the bones is the angle of the pose plus `rest`. The two bodies have ranges of their own. Where the numbers come from: [Sources](../sources.md#the-limits-of-the-joints).

The rig itself stops nothing: a posing interface asks. `Together` in `viewer/src/engine/limits.ts` is the reference runtime (`outside(angles)`: what a pose breaks and by how much; `room(joint, rotation, angles)`: how far one rotation may go with the others as they are); `limits` in the port data tests a port ([Testing a port](testing-a-port.md)).

**Using them:** let a rotation go as far as `room` says and no pose outside arises. A pose that comes from elsewhere and lies outside is shown, and its rotations move only towards the inside. Near the far ends of `limit` the surface can fold or a muscle lose some of its volume, the more so with several limbs there at once.

## The rules

Each entry of `jointRules.rules` has a `name` and holds for the joints it names (one entry for each side, one for each joint of a chain):

| `name` | What it says |
|---|---|
| `hamstrings` | A straight knee holds the thigh back: flexion to 140 (easy 90), 0.75 more for each degree the knee bends |
| `rectus_femoris` | A thigh held back stops the bend of the knee: 1.6 less for each degree |
| `hip_extension` | The thigh goes back 30 (easy 15), and to 55 only where it opens to the side and turns out |
| `hip_abduction` | The leg goes 55 (easy 40) to the side, further with the hip bent (the pelvis tipped forward) or the leg turned out |
| `hip_adduction`, `hip_rotation` | How far the thigh is drawn in and turned, by its flexion |
| `knee_rotation` | A straight knee is locked; it turns to −30 and 40 from a bend of 30 on, and hardly outwards when bent right up |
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

An arm's four rotations give the same position in many ways, so the rules take it by where it points: `upper_arm_r.lift`, `.plane`, `.turn` and `.rhythm` in `of` and `by`, in degrees. `jointRules.arms` has two unit vectors for each upper arm in the rest pose: `bone`, along the humeral rotation axis towards the elbow, and `fore`, the forearm direction at 90 degrees of elbow flexion projected perpendicular to that axis. The forearm line joins the midpoints of the ulna and radius at their two ends. Each end is estimated from the facing bone surfaces. This is a geometric reference on the model. Turn both by the arm's named rotations (`q` of [Named angles](poses.md#named-angles), before the shoulder rhythm: the direction against the chest) to `u` and `f`; for the left arm change the sign of their `x`. Then

```
lift  = acos(-u.y)                              0 hanging, 90 level, 180 overhead
plane = atan2(u.z, -u.x)                        0 out to the side, 90 forward, -90 behind, 135 across the chest
h     = normalize(u.z, 0, -u.x)                 level, square to the arm; (0, 0, 1) and plane 0 where the arm hangs straight down or stands straight up
turn  = atan2(dot(f, cross(u, h)), dot(f, h))   0 with the bent forearm level, outward positive
rhythm                                          what the shoulder rhythm turns the blade up (poses.md, Shoulder rhythm)
```

## Contact

`contact.shapes` are capsules: a line between two `ends` (rest pose, model space) with a `radius`, carried by a `joint`. `contact.pairs` lists which of them are asked and how many metres (`overlap`) two may lie in each other: the sum of their radii less the distance between their lines. They are fitted to each body so that the overlap is how deep the limb lies in it, to about 1 cm for the arm and 2 for the palm and the thigh, and a posing interface can let a hand slide along the body by them. What is not listed is not asked: neighbours along a limb or the trunk, the upper arm against the chest's middle, the thigh against the pelvis. How deep a limb lies in the surface itself only the pipeline measures ("limbs out of the trunk").
