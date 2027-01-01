# Roles and stretch

For an app that shows which muscles an exercise works, and how hard, or which ones a pose stretches. Both can be worked out for any pose, also one that a user has just made: [the work](#the-work-of-a-pose) and [the stretch](#the-stretch-of-a-pose). Or the app names the muscles itself, in roles.

## The work of a pose

The work of a muscle is the share of what it can do, from 0 (at rest) to 1. Over 1 a muscle would have to be stronger than that of somebody who trains. Standing at ease no muscle comes past 0.1; the hard part of a push-up or a chin-up takes a half to two thirds of the muscles that lead, a push-up in a handstand nearly all. Paint it on one ramp from the grey of the muscles to the full colour of `drives` (`workColor` in `viewer/src/engine/roles.ts`), some fifteen times a second.

`viewer/src/engine/work.ts` with `pulls.ts` beside it is the reference, checked against the pipeline for every example. It needs `masses`, `muscles` and `work` of the metadata, the pose with its place in the world, and its `hold` with the props of its setup. In steps:

1. **Weight.** Each entry of `masses` is two points, `offset` plus and minus `rod` from its `joint`, each with half of `share` times `work.weight` kilograms. Gravity pulls on them, and in a movement their acceleration counts as well: second differences over the frames, smoothed over a tenth of a second.
2. **What touches.** The points of `work.skin` move with their joints. Those less than `work.touch` above the floor push on it, and so do those of a held anchor's region on its box or wall. Of the points of one bone the six that lie farthest out are enough. Each pushes straight and in four leaning ways, as far as `friction` lets it. A hand on a bar pushes in every way round it, at two places on the bar's own line 3 cm to either side of its grip; a hand on a ring pushes along the strap. A radial push at the grip loads the finger flexors if its moment about the knuckles would open the hand. Any other part of the body that rests on a bar is pushed away from its line, or from its end, as from a floor. A pose without a hold stands on its lowest point. A head that touches the floor without being held there pushes at its lowest point alone, midway between points that are equally low, with `head` newtons at most.
3. **What is carried.** Each load, a weight or a pull, is a body of its own ([below](#loads)): what pushes on it at the places that hold it adds up to its weight, its acceleration and its `force`, and turns it round its middle in no way. A hand holds it as it holds a bar: with the fingers where it pulls out of them, with the palm where it rests there.
4. **Bone and ligament.** The ribs push the shoulder blade at `ribs`, and cannot pull it; the collarbone props its outer end, and `collarbone` holds that end where the shoulder is as far down or up as it goes, with no more than `most` newtons. The blade pushes the head of the humerus out of its `socket`, leaning no further than the `rim` lets it, and cannot pull it; only the `capsule` holds a little beyond that. `stops` hold elbow, knee, hip and wrist near the end of their way.
5. **Stretched tissue.** Behind a straight leg raised high and along a rounded back, tissue pulls by itself. `work.tissue` has its torque in some of the turns: `rest + Σ torque × e^(Σ by × angle)`, with the angles in degrees and no more than `most` either way. Up to that much it takes off the load, all of it for the cost of `bone`. It never pushes a pose further.
6. **Balance.** In every turn of every joint, every slide of a shoulder blade and of the head of a humerus in its socket, and for the whole body, the weight beyond it, what pushes there and the pull of the muscles that pass it add up to nothing. A line pulls with at most its `newtons` times its `strength` in `work.fibres`, at its lever arm there. Where `work.fibres` has a `best` length for it, it pulls less when it is shorter or longer: times `f((length - best) / reach + 1)`. In a movement it pulls less the faster it shortens and more while it gives way: times `g(speed / (work.fastest × fibre))`, with the speed in metres a second, below 0 as it shortens, as the mean over a tenth of a second before and after. It never keeps less than `work.least` of its force.
7. **Sharing.** Many ways of sharing the load meet this. The one that counts has the least sum of the cubed work of all lines, each by its volume (`work.volumes`), and of the squares of all pushes times their `costs`. A muscle works as hard as its lines do on average, by their `newtons`. A joint may lie `slack` metres off the line of its load, so a second pass takes that much off its torques for next to nothing; as Newton's method bounces at so low a cost, start it from the result at ten times `costs.slack`. On 70 unknowns, and six more for every load, it takes 3 to 5 ms on a laptop from the pose before, 7 to 12 without one.
8. **Muscles without a line** work as hard as those that `with` names, on average.

The force of fibres by their length `l`, between 0.4 and 1.8 times the best, and by their speed `v`:

```
f(l) = 0.815 exp(-((l - 1.055) / (0.162 + 0.063 l))² / 2)
     + 0.433 exp(-((l - 0.717) / (0.2 l - 0.03))² / 2)
     + 0.1 exp(-((l - 1) / 0.354)² / 2)
g(v) = 0.8825 - 0.3211 asinh(-8.149 v - 0.374)
```

Two facts belong beside the colours, in words:

- **It falls,** when what stays out of balance of the whole body is more than its weight at 8 cm, in a movement for half a second on end. A shorter while turns the body by a few degrees at most.
- **How strong one has to be at least,** however the muscles share the load: `Σ v x² (x + 0.01) / Σ v x (x + 0.01)` over all lines, with `x` the work of a line and `v` its volume. Over 1 nobody who trains can hold it, and at 2 it takes twice that strength.

Least sure are the lower trapezius in pulls and the muscles that only steady a joint, which show too little, such as the deltoids in a handstand.

### Loads

What a hand holds or what lies on the body comes from the app, with `loads` beside the hold (`Support` in `work.ts`):

```js
loads: [
  { at: [anchors.palm_r, anchors.palm_l], mass: 20 }, // a bar in both hands
  { at: [{ joint: "spine_05", offset: [0, 0.06, -0.06] }], mass: 40 }, // a weight on the back
  { at: [anchors.palm_r], force: [0, 50, 0] }, // a band that pulls the hand up
]
```

`at` names the places that hold it, each `offset` metres from its `joint` in the rest pose as in `anchors`; the middle of a handle lies at `palm_r` or `palm_l`. Its own middle is midway between them. `mass` is in kilograms, `force` in newtons along the axes of the world. Give what both hands hold as one load: they push and pull each other through a bar, which two halves of it would not let them. The pose counts as it stands: a weight that hangs straight below the shoulder is left to the hand, but one that hangs 10 cm beside it works the shoulder.

Over a clip, `loads(frame, world)` of its `Reel` gives them for each frame, so that a band pulls towards its other end and harder the longer it gets. Keep as many of them in every frame, as their acceleration counts: what is not picked up yet has the mass 0.

## Roles

An exercise can also show muscles and tendons in roles that the app gives, several at once, each in its own colour: `drives` (moves the load), `assists` (helps), `holds` (keeps a joint or the trunk still) and `stretched`. Where an app gives roles, they count instead of the work.

Paint a role like a highlight: its colour into the structure's palette cell, and in the normal view into the cells of its `surface` as well. A structure shows one role; the viewer takes the first of drives, assists, holds, stretched.

**Intensity.** A role may come with an intensity from 0 (barely) to 1 (at its hardest, or stretched far); without one it is 1. The colour runs from the role's light colour at 0 to its full colour at 1, so the darker, the harder used or the further stretched:

```
colour = round(light + (full - light) * intensity)   per channel, sRGB
```

Suggested colours, which stay apart from each other, from the highlight red, the muscle grey, bone and tendon, with full colour vision and both kinds of red-green colour blindness:

| Role | light (intensity 0) | full (intensity 1) |
|---|---|---|
| `drives` | 255, 252, 135 | 240, 100, 0 |
| `assists` | 255, 252, 135 | 250, 180, 80 |
| `holds` | 255, 252, 135 | 250, 245, 40 |
| `stretched` | 125, 180, 250 | 44, 114, 194 |

The three activation roles share their light colour, so at the same intensity a stronger role is darker and a muscle barely in use looks the same whatever its role. A fascia lit through `surface` takes the highest intensity among the structures beneath it.

**Example data.** The example clips and the poses that show an exercise carry `use`: the muscles they use, by role, each with its side and an intensity. It shows the feature with the example movements; your exercises bring their own, in the same form. The intensities are this project's estimate from the movement, not measured (`rig/usage.yaml`, [ADR 63](../adr/63-muscle-work-is-worked-out.md)).

`use` of the pose `plank`, shortened:

```json
"use": {"drives": {"rectus_abdominis_r": 0.45, "rectus_abdominis_l": 0.45, "external_oblique_r": 0.45},
        "assists": {"gluteus_maximus_r": 0.28, "gluteus_maximus_l": 0.28},
        "holds": {"erector_spinae_r": 0.17, "erector_spinae_l": 0.17}}
```

## Over a clip

A muscle does not work equally hard all the time. A clip of a motion file may say so with `effort` beside its `use`: for each muscle a list of percentages at even steps from the clip's first frame to its last, whose highest is the muscle's intensity in `use`. The clips with `use` in `human-muscle-rig.motion.json` and the moves of `motion/` have it, ten steps a second. In between, the intensity lies on the line from step to step:

```js
const share = (time / clip.duration) * (steps.length - 1); // steps = effort.latissimus_dorsi_r, or .latissimus_dorsi for both sides
const [before, after] = [steps[Math.floor(share)], steps[Math.ceil(share)]];
const intensity = (before + (after - before) * (share % 1)) / 100;
```

Paint with it as the clip plays; some fifteen times a second are enough. The colours run from almost the grey of the muscles then, not from the light colour of the table, so that a muscle at rest looks at rest and lights up as it works (`roleColor` with `atWork` in `viewer/src/engine/roles.ts`). The numbers are estimated from the movement on the male body, not measured. They are least sure for the lower trapezius, the rotator cuff, the side of the deltoid, the wrist and feet against a wall; biceps and abdominals come out too weak beside chest and shoulder.

## The stretch of a pose

Checked against the pipeline for every pose; `viewer/src/engine/stretch.ts` is the reference.

Every muscle and tendon that spans a joint lists `attachments`: the line along which it pulls, from where it attaches at one end to where it attaches at the other, through places on the bones between. A point is `offset` metres from its `joint` in the rest pose and moves with it; that joint may be one of those in between, as `shin_ease1_r`, half way through the bend of the knee. On its way to a point the path passes the joints its `wraps` name, on the side `side` of each. The stretch is the length of the path in the pose over its relaxed length, the longer of its lengths at rest and in the pose `stand`, as the rest pose turns the forearms further out than anybody stands; from `stretch.threshold` (1.045) on, the structure counts as stretched. Choose your own threshold if your exercises need it.

With R and t the world rotation and position of every joint, q its local rotation, and angle(x, y) = acos(x · y) for unit vectors:

```
point    = t[joint] + R[joint] * offset
segment  = |point - previous point|, plus for each of the point's wraps:
  c      = t[wrap.joint]
  side   = R[parent of wrap.joint] * slerp(identity, q[wrap.joint], 0.5) * wrap.side
  a, b   = distances of the previous point and the point from c; u, v the unit directions to them
  short  = angle(u, v)
  via    = angle(u, side) + angle(side, v)
  f      = (u + v) · side / |u + v|            (0 where u + v is 0)
  w      = clamp((0.1 - f) / 0.2, 0, 1)
  angle  = short + w * (via - short)
  radius = the smallest of wrap.radius, a and b
  touch  = acos(radius / a) + acos(radius / b)
  length = sqrt(a² + b² - 2ab cos(angle))                           if angle <= touch
           sqrt(a² - radius²) + sqrt(b² - radius²) + radius * (angle - touch)   otherwise
  add length minus |point - previous point|
length   = sum of the segments; at rest every rotation is the identity, in `stand` it is that of `poses.stand`
```

The intensity of a stretch is how far it lies beyond the threshold: (ratio − `stretch.threshold`) / (`stretch.full` − `stretch.threshold`), at most 1, with `stretch.full` = 1.2 (20 % longer than relaxed).

`wrap.side` is the side on which the path passes the joint at rest, and turns with half the joint's rotation, as the tissue round it does. While it lies towards the short way between the two points (f at least 0.1), the path takes the short way: straight, or round the sphere where the straight line would cut it. Once it has turned behind (f at most −0.1), the path goes from one point via the side to the other, round the outside of the bend. In between the angle blends linearly, so the length changes continuously with the pose (short of a joint turned half round from rest, where its half rotation has two answers). The root translation does not matter.

A ratio compares a structure with itself; between two structures it says nothing about which stretch is felt more. Paths are lines, so a fan-shaped muscle and a long one read less than their most stretched part. Rectus femoris counts as stretched only with the knee bent.
