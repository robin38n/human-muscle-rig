# Roles and stretch

For an app that shows which muscles an exercise works, and how hard, or which ones a pose stretches: the colours, the intensity and the computation of the stretch.

## Roles

An exercise shows muscles and tendons in roles, several at once, each in its own colour: `drives` (moves the load), `assists` (helps), `holds` (keeps a joint or the trunk still) and `stretched`. Which muscles work is the app's own data: a pose cannot tell. Which ones a pose stretches, the metadata lets you compute ([The stretch of a pose](#the-stretch-of-a-pose)).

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

**Example data.** Poses and clips the base has literature for carry `use`: the muscles they use, by role, each with its side and an intensity. It shows the feature with the example movements; your exercises bring their own, in the same form. The sources, the rule for the intensity and a confidence per entry are in `rig/usage.yaml` and [ADR 11](../adr/11-roles-and-stretch.md). Most intensities are derived from the role (drives 0.8, assists 0.5, holds 0.3), measured ones exist for the chin-up only.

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

Paint with it as the clip plays; some fifteen times a second are enough. The colours run from almost the grey of the muscles then, not from the light colour of the table, so that a muscle at rest looks at rest and lights up as it works (`roleColor` with `atWork` in `viewer/src/engine/roles.ts`). The numbers are estimated from the movement, not measured: [ADR 11](../adr/11-roles-and-stretch.md) says how, and where they are weak.

## The stretch of a pose

Checked against the pipeline for every pose; `viewer/src/engine/stretch.ts` is the reference.

Every muscle and tendon that spans a joint lists `attachments`: a path from where it attaches at one end to where it attaches at the other, through where it lies on the bones between. A point is `offset` metres from its `joint` in the rest pose and moves with it. On its way to a point the path passes the joints its `wraps` name, on the side `side` of each. The stretch is the length of the path in the pose over its length at rest; from `stretch.threshold` (1.045) on, the structure counts as stretched. Choose your own threshold if your exercises need it.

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
length   = sum of the segments; the rest length is the same with every rotation the identity
```

The intensity of a stretch is how far it lies beyond the threshold: (ratio − `stretch.threshold`) / (`stretch.full` − `stretch.threshold`), at most 1, with `stretch.full` = 1.2 (20 % longer than at rest).

`wrap.side` is the direction halfway between the two points seen from the joint at rest, and turns with half the joint's rotation, as the tissue round it does. While it lies towards the short way between the two points (f at least 0.1), the path takes the short way: straight, or round the sphere where the straight line would cut it. Once it has turned behind (f at most −0.1), the path goes from one point via the side to the other, round the outside of the bend. In between the angle blends linearly, so the length changes continuously with the pose (short of a joint turned half round from rest, where its half rotation has two answers). The root translation does not matter.

A ratio compares a structure with itself; between two structures it says nothing about which stretch is felt more. Paths are lines, so a fan-shaped muscle and a long one read less than their most stretched part ([ADR 11](../adr/11-roles-and-stretch.md)).
