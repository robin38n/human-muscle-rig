# Bake and check your own files

For anyone who makes poses and clips for an app: the command that bakes a motion file, what it writes, and the rules a failure names.

## The command

In a checkout of this repository with the model built (`pipeline all`):

```sh
uv run python -m pipeline motion my-poses.json             # a motion file, or a folder of them
uv run python -m pipeline motion my-poses.json --blender   # with renders
```

reads the files on top of the examples as `rig/motion/` writes them, so a pose may start from an example by `base` and a clip may name one in its keys; a name in your files replaces the example's. It bakes your poses and clips on the built model and judges them on both models: range of motion, deformation, structures stay apart, broad muscles lie close, limbs out of the trunk, anchors and props, the grip on a bar (the bar within 30° of the line of the hand it lies along, a held hand sliding at most 5 mm along it), the stance and the balance (below), see-through, the lighter surface following the full one, and the stretch of your poses and clips. A clip's frames are judged as poses are, by the same limits ([ADR 36](../adr/36-limits-by-what-shows.md)).

It prints PASS or FAIL for each and exits non-zero on a failure; a failure names its value, the limit, the pose or clip frame and the place (the structure, the anchor or the foot). The release files do not change; the results go to `build/motion/<name of the folder, or of the file without its extension>/` (`--out` names another folder):

| File | Content |
|---|---|
| `baked.json` | your poses in the form of the metadata's `poses`; your clips in the form of its `clips` with their frames, `rotations` per joint (a quaternion for each frame) and `rootTranslation` per frame; the setups they use; your places (`anchors`) in the form of the metadata's anchors. For an app without a solver (`BakedFile` in Swift). |
| `motion.json` | your poses and clips resolved as the examples are, with your places as written |
| `human-muscle-rig.clip.<clip>.usdz`, `.json.deflate` | each clip as a USDZ and as a compact file, as in the release |
| `renders/` | with `--blender`: each pose, and each clip at its `checkAt` times or else at its keys, on both models |
| `report.json` | the checks |

## From the viewer

The viewer (`pnpm viewer` in a clone) makes such files by hand. Its Joints tab sets the angles within their limits, what each anchor is held on and which limbs reach; "Save file" writes the pose, every joint by its own name to 0.01°, with its `setup`, `hold` and `reach`. Its Clips tab makes a clip of such poses as keys. "Open file" shows a motion file beside the examples. To have a folder of motion files listed beside the examples whenever the viewer starts, name it in `VIEWER_LIBRARY` (several separated as `PATH` is; by default `build/library/`, and without one the repository's own files, `motion/`), as in `VIEWER_LIBRARY=~/my-moves pnpm viewer`.

Two things the viewer does otherwise than `pipeline motion`:

- `base` builds on the examples as they ship, every joint by its own name, so a twin or chain written over a joint the example sets adds to it: name the joint itself (`shin_r`) to replace it. The pipeline builds on `rig/motion/` as written, where some examples set twins.
- `hang` is the pipeline's; the viewer shows such a limb by the angles written.

## The body against props

A held anchor lies at most 5 mm off its target and the tissue round it at most 5 mm from the prop; the body lies at most 8 mm in a prop or under the floor, 15 mm where a place held on that prop presses in. A failure names the prop and the part: `pose thigh_through_bar: bar into thigh_r by 56.2 mm (limit 8)`.

**Rings:** the body against each ring and strap where the hands put them (into it at most 8 mm, 15 mm where it holds, measured from the body and from the tube's middle and the strap's edges), the strap as drawn within 5 mm of its length (longer: it would stretch; shorter: it would have to push), and the hand's line at most 30° off square to the line to the strap's top (its tube along the hand, as on a bar).

**A band,** in every pose and clip frame: not slack and not stretched past `longest`; its straight line at most 8 mm inside the body (the last 2 cm at the body's end left out) and at most 8 mm inside a prop or under the floor (the first 2 cm at `at` left out).

## The stance

A foot is held flat on the floor where its heel and ball are held, each on the floor or by a pin within 5 mm of it. Then:

- Heel and ball stay within 5 mm of the floor (the heel by its underside) and within 5 mm of where they were when the foot was first held so.
- The sole turns at most 3° off level about its length.
- Where the feet bear weight, the knee lies at most 100 mm from the line through heel and ball towards the body's middle and 50 mm away from it.

Feet held flat bear no weight where the figure rests on the floor alone and its centre of mass ([The balance](#the-balance)) lies at least 10 mm inside the support of the other places held on the floor (their skin within 1 cm of it): seated and leaning back on the hands, a figure may let its knees fall anywhere. The places held count, not everything that touches. A figure held by a prop has its knees judged. A foot that stands on the floor unheld (some part of it within 1 cm) keeps heel and ball within 5 mm of where it came down; in a clip's flight no foot is judged.

## The balance

For every pose and clip frame, on the floor or held by a prop, but not in the air (no point within 5 mm of the floor) or in a clip's flight. The reasons: [ADR 20](../adr/20-balance.md) and [ADR 41](../adr/41-balance-on-equipment-at-rest-and-moving.md).

**The centre of mass** is the mean of the centres of ten body segments (sixteen with the sides) weighted by their masses. The metadata lists them as `masses`: each segment's `share` of the body's mass, the shares summing to 1, the `joint` that carries its centre, and the centre's `offset` from that joint in the rest pose.

**The support on the floor** is the convex hull on the floor of the skin's points within 1 cm of it. The centre of mass projected on the floor must lie inside it by at least 10 mm.

**Held by a prop,** the support is the convex hull, seen from above, of every place that holds it: the skin's points within 1 cm of the floor (where one lies within 5 mm) or of a box's face held (a box's top, a wall) and over that face, not beyond its edges, the held anchor's point on the axis of a bar, and the top of a ring's strap (`at`). Some holds also hold a turn:

- Hands closed round bars (`palm`, `false_grip`, `palm_heel`) at heights more than 1 cm apart also hold a turn: where one hand is above the other (a pole) the figure is answered anywhere, else the support stretches without end along the line between them seen from above.
- A hand closed round a bar and a place held on an upright face of a box more than 1 cm above or below it hold a turn one way: the face pushes the place off it along its normal and the hand pulls the other way, so the support stretches without end along the face's normal where the place lies below the hand, against it where above; a face only pushes.

Two hands on one level bar thus carry the centre of mass in the upright plane through the bar, one hand on its plumb line. On a bar or ring the centre of mass may lie at most 75 mm off the support (a support without area, a line or a point, has no inside); on the floor, a box or a wall alone it lies at least 10 mm inside.

**In a clip** a frame passes at rest, as it moves or as its momentum carries it, whichever leaves it further inside:

- **As it moves,** the point where the holds have to push takes the centre of mass's place, `c + ((y − c_y)(a − g)_h + (L'_z, −L'_x)) / (a − g)_y` with `a` the centre of mass's acceleration, `g` gravity, `L'` the rate of change of the angular momentum about it per unit of mass (each segment a thin rod of its length) and `y` any height between the lowest and highest place, from second differences of the frames averaged over two frames each side, a clip that does not loop at rest before and after it.
- **Carried by its momentum,** the frame counts at its distance inside plus √((h + k)² − h²), where `h` is the centre of mass's height over the lowest place and `k = L² / (2 I g)` the height that the body's turn about the support's nearest edge, as one body, lifts it by: `L` its angular momentum about that edge towards the support and `I` its moment of inertia about it per unit of mass (the same rods, at their speeds from central first differences averaged as above); turning away from the support, the distance at rest.

So a swing timed as gravity swings it, a quick pass over a bar and a throw onto the hands pass; a pause or a slow creep off balance fails. The check names the worst frame, its distance and the way out of the support in the body's terms ("in front", "behind", "to the left", "to the right", "towards the head", "towards the feet"): `pose tuck_beside_bar: centre of mass 701.6 mm off what holds it (at most 75 off), towards the feet`.

A pose without `hold` is placed on the floor by its rule and judged on what that leaves touching it; a pose that a clip of the file takes as a key and that has no hold of its own is judged in the clip's frames instead, where the clip's holds place it. A squat of two poses needs a key passed halfway down and up (`pass`, as `squat_50` in the example), with the hips back and the trunk forward: the joints interpolate one by one, and between the two poses the centre of mass would pass behind the heels.

## Not possible in a file

A flat palm on a parallette bar (as a cylinder it holds the palm on a line), `hop` or `lift` with holds, a limb that bends to a place held on the body (a hand held on the body is met by the pose's angles), and a flight that travels in directions its landing leaves free. `hang` is computed by the pipeline only (the runtime's `sample` plays `pass`), and the files of a new setup are not written. What a pose cannot reach or hold: [Limits](limits.md#what-the-surface-does-not-hold).
