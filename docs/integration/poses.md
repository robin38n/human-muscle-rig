# Poses and clips of your own

For an app that turns named angles into joint rotations itself, or mirrors a one-sided pose. An app that plays only what `pipeline motion` baked ([Bake and check](baking-and-checks.md)) needs [The other side](#the-other-side) at most.

`viewer/src/engine/rig.ts` is the reference at runtime: `Rig.solve` takes named angles and returns the local rotation of every joint with these rules applied, and `Rig.compose`, `limit` and `easy` give one joint's rotation and its range. `pipeline/pose.py` is the pipeline's. The poses in the metadata already hold the results of all rules below; [the guide](../INTEGRATION.md#your-own-poses-and-clips) shows how to set one.

## Named angles

Every joint in `joints[]` lists its named rotations in `dof`, each with a unit axis; the rest rotation of every joint is the identity. A positive angle does what the name says on either body side (`flexion` bends forward, `abduction` lifts away from the body). Build the joint's rotation by multiplying the axis rotations in the order `dof` lists them, the first being the outermost:

```
q(joint) = rot(dof[0].axis, angle0) * rot(dof[1].axis, angle1) * ...
```

**Upper arm.** The upper arm has four rotations for its three degrees of freedom. `horizontal` comes first: it turns the arm about the trunk's vertical after `flexion`, `abduction` and `rotation` have placed it, so an arm held out to the side swings back behind the body (`abduction: 80, horizontal: -40`, as in the pose `doorway_stretch`) or round to the front. At 0 the other three mean what they meant without it. Several angle sets then give the same arm; `Rig.decompose` reads one back with `horizontal` at 0 wherever the other three reach it exactly within their limits. `flexion` reaches -100 behind the body, and the shoulder rhythm turns the blade down as the arm goes back. An arm raised to the side turns outward with it ([`arm_turn`](limits.md#the-rules)): beyond about 134 of `abduction` it needs `rotation`. `abduction` ends at 170: the rest pose holds the arm 10.7° out, so 170 stands it upright beside the head.

**Shin.** The shin has a second rotation, `rotation`, about its own length as `flexion` has placed it: positive turns the foot outward under the knee, on either side, as the thigh's `rotation` does at the hip. It leaves the ankle where it is. A bent knee turns this way, and a squat on feet planted turned out needs it: with the shin turned about 20° inward the knees bend over the feet instead of falling inside them. A straight knee is locked: the limits (-30 to 40, `easy` -25 to 30) are those of a bent knee, and the rule `knee_rotation` ([Limits of a pose](limits.md#the-rules)) leaves a straight one -5 to 10.

**Hand.** The hand's `flexion` turns about a line square to the forearm and parallel to the palm: at `flexion` -94 the palm lies square to the forearm, flat on the floor under an upright one. The limit is -103: on flat palms a straight arm leans no further than about 9 cm ahead of the wrist, and a lean beyond that lifts the heel of the hand or takes a handle.

**Limits.** Each joint also carries `limits`, the range of motion per rotation in degrees: `limit` is how far a rotation may go, `easy` how far the joint goes by itself before its neighbours should start to help. Clamp to `limit`; use `easy` to decide when a reaching hand brings the shoulder blade and the spine along. The two bodies have ranges of their own. Angles and ranges count from the rest pose, and there some joints are bent already: `rest` says by how much, and a goniometer reads the angle of the pose plus `rest`. The elbow has 12, so at `flexion` -12 the arm is straight. The joints of the spine and of the neck have ranges of their own, as a body bends and turns there. `root` has no limits: it turns the whole figure. A rotation at the end of its range asks something of the others: `jointRules` and `contact` ([Limits of a pose](limits.md)).

## Six rules beside the angles

What the pipeline does for its own poses and clips, and you have to do as well when you pose by hand:

- **In-between joints.** `upper_arm`, `thigh` and `radius` come with joints named `<joint>_ease1` and `_ease2`, `forearm` and `shin` with `_ease1` alone (the side comes last: `thigh_ease1_r`). They carry the soft tissue around the joint so that a large rotation bends it in stages. `kneecap` works the same way: it hangs on `shin_ease1`, which has half of the rotation of `shin`, and adds 0.16 of it. Each has an `ease` entry: `{"of": "thigh_r", "share": 0.333333}` (a third and two thirds, a half where there is one). Set its rotation to that share of the rotation of the joint it belongs to: `slerp(identity, q(of), share)`. The kneecap itself follows its joint: if you forget it, the kneecap stays behind in front of the thigh bone as the knee bends. No bone follows the others, so there it only costs deformation quality.
- **Shoulders drawn up.** `shoulder.elevation` lifts the whole shoulder, as in a shrug or in a hang, where the weight draws it up beside the head. It turns the collarbone up at the breastbone, and the blade turns back on it by most of that, or it would tip off the ribs. `drivers.with` lists what a rotation so brings with it on its own side, by joint and rotation: `{"acromion.level": {"shoulder.elevation": -0.85}}` adds -0.85 times the pose's `shoulder.elevation` to `acromion.level`. Do this first, on the angles. The arm keeps its direction. How much a pose needs goes by what loads the arms: 21 hanging by the hands, where the body's weight pulls the shoulders up beside the head; 7 to 8 pushing up overhead, as in a handstand; 0 with the arms held up freely, which the rhythm below raises enough. An arm goes no further up on the chest than some 156 in most people, so arms straight overhead take a bent-back upper spine as well (`arms_overhead`).
- **Shoulder rhythm.** A raised arm takes the shoulder girdle with it. Use `bone` from [the arm rules](limits.md) for the arm direction. It follows the upper arm’s `rotation` axis towards the elbow. For files without arm rules use the line to the elbow joint. This keeps the blade still during pure axial rotation, even when the hinge is off that line. Collarbone and blade turn as a chain: `girdle` at the breastbone carries both, `shoulder` in the same place is the pose's own, `acromion`, where collarbone and blade meet, turns the blade on the collarbone. No pose sets `girdle` and `acromion` (`driven` in `joints[]`). `drivers.shoulder_rhythm` holds the rule: for an arm lifted `a` degrees from its hanging direction and pointing `b` degrees behind the plane of the shoulders (`asin` of minus its z in the trunk's axes, 0 in front), take `t = r(a) - 2 * r(b)` with `r(x) = clamp((x - from) * share, 0, limit)` (an arm hanging back behind the trunk turns the blade down; one at shoulder height swung back within the limit of `horizontal` still turns it up, by less) and add `t` times its number to each rotation `split` names, on the arm's side. Then pre-multiply the arm's rotation by the inverse of what the joints between the trunk and the arm turn together (`girdle`, `shoulder`, `acromion`, `scapula`, in this order), so that the arm keeps the direction you gave it. It applies to every pose, arms that carry weight included: a body turns the blade up with a raised arm whether or not the hand bears weight. Weight on the hands changes how high the blade sits and how far round the chest it slides, which a pose sets with `scapula.elevation` and `protraction`.
- **Collarbone.** The shoulder blade's own joint lies inside the chest, so that the blade glides over the ribs when a pose turns it. The collarbone has no rotations of its own. Each entry of `drivers.follow` names a `joint` that follows another (`of`): `point` is where the two meet in the rest pose (right side; mirror x for the left). Rotate `point` with `of` about its place, then with each joint above it up to, not with, the parent of `joint`, and turn the collarbone by the shortest arc from its rest direction to that point.
- **Riders.** Joints with a `keeps` entry ride on their parent's bone and keep the orientation of the joint `keeps` names. Muscles that cross the shoulder and the outer hamstring at the knee hang on them and so run straight. When all other rotations are set, give each `q = inverse(world rotation of its parent) * (world rotation of keeps)`. No bone follows them, but without them these muscles twist with the arm or the shin. Between the frames of a clip they interpolate as every joint.
- **Floor contact.** Rotating `root` turns the whole figure; nothing moves it back onto the floor. Either take `rootTranslation` from a pose, or lower the figure by the smallest y of your posed vertices.

Arms that hang by gravity and rest against the body (`hang` in [Motion files](motion-files.md#a-pose)) only the pipeline computes. Test your port against the [reference data](testing-a-port.md).

## Fingers and chains

The figure has 122 joints, of which 38 ride on a bone (above) and 18 lie in between, the two of the kneecaps among them. Each finger bends at three joints of its own, square to its bones: `index_01`, `index_02`, `index_03`, and likewise `middle_`, `ring_` and `little_`, each with `_r` or `_l`; the thumb has `thumb_01` to `thumb_03`.

`chains` names runs of joints that one entry of a pose sets: `spine`, `neck`, and the finger rows `fingers_01` to `fingers_03` (that row of all four fingers, on both hands: `index_01` to `little_01`, and so on). A single angle applies to each joint of the chain, a list gives one per joint. To close one finger round a bar, set its own joints.

## Clips

A clip is a list of keyed poses. Pose the keys with the rules above, interpolate each joint's rotation between them (the pipeline uses slerp with a smooth ease in and out, `u = s²(3 − 2s)`; the forearm turns by more than half a turn from palm down to palm up, so for a joint with one rotation blend its angle: that goes the way through its range, not the shorter one), and set the result every frame (`quaternion` of the bones in three.js, `jointTransforms` in RealityKit), with that frame's root translation. On equipment and on hands and feet, [the holds](placing.md) give that translation, and the root's rotation where the figure has to turn.

A key that the motion should go through without stopping (the hands keep their place on a bar through a chin-up, where a key halfway must not make them slide) is written with `"pass": true` in a motion file: it joins the keys before and after it under one ease, and the joints follow a smooth curve through them. The baked clip in the files has no such key; an app interpolating its own keys does the same by easing over the run of keys instead of at each (`Motion.sample` in `pipeline/pose.py`: Catmull-Rom built from slerps, for a joint with one rotation from its angles; `sample` in `viewer/src/engine/keys.ts` is the same in the reference runtime).

## The other side

A pose or clip of a one-sided movement is written for one side. The other is its mirror image in the plane x = 0, which the app makes as it shows it. The skeleton at rest, the muscles, the anchors and the lighter model are alike on both sides (only skull and spine are not quite), so nothing has to be placed or solved anew:

| | On the other side |
|---|---|
| `rotations`, of a pose or each frame | a joint has its twin's (`joints[].mirror`, itself on the midline) as `[x, -y, -z, w]` |
| `rootTranslation` | `[-x, y, z]` |
| `use`, and roles of your own | the twins of the structures (`structures[].mirror`; one without it stays) |
| `hold`, `holds` | the twins of the anchors (`_r` and `_l` change places; one without a side stays), each target's `point`, `axis` and `normal` with x negated, a `body` target's `anchor` its twin; `prop`, `tilt` and `from` stay |
| `props` of a setup | `at` with x negated, a band's `anchor` its twin; no shape has a right and a left |

```js
const twin = new Map(meta.joints.map((joint) => [joint.name, joint.mirror]));
const otherSide = ({ rotations, rootTranslation: [x, y, z] }) => ({
  rotations: Object.fromEntries(Object.entries(rotations).map(([joint, [x, y, z, w]]) => [twin.get(joint), [x, -y, -z, w]])),
  rootTranslation: [-x, y, z],
});
```

Do it once, to the pose or the interpolated frame before it goes onto the figure; the stretch, the centre of mass and the angles read off what is shown are then those of the side shown. An animation the engine plays by itself shows the side written: set the frames yourself ([Compact clip files](animation.md#compact-clip-files)). Put each prop's node of the setup's file at its mirrored `at`; rings and a band come out of their rules unchanged ([Rings](equipment.md#rings), [A band](equipment.md#a-band)), from the mirrored `hold` and `props` and the figure as shown, so that a ring stays in the hand that holds it. In three.js, which turns the faces of a node scaled by a negative number the right way out, it is simpler to place rings and band for the side written, by the joints as that side has them, and to scale the setup's node by −1 along x.

`viewer/src/engine/mirror.ts` is the reference.
