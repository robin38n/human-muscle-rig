# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Releases follow SemVer on the asset contract described in `docs/INTEGRATION.md`.

## Unreleased

### Added: roles and stretch
- Muscles in use with an intensity: example poses and clips carry `use`, the muscles they use by role, each from 0 to 1 (`rig/usage.yaml`, compiled from the literature); a role's colour runs from a light colour at intensity 0 to its own at 1, and the stretch takes the intensity of how far it goes beyond the threshold (`stretch.full`); the viewer has the switch In use beside Stretched, with a legend at the bottom right, and the verification shots show both in three renderers (`docs/DESIGN.md` §11).
- Muscles and tendons as activated (`drives`, `assists`, `holds`) or `stretched`, with suggested colours; every muscle and spanning tendon lists `attachments`, a path through where it lies on bone, whose length posed over at rest is its stretch (default threshold under `stretch`), computed in the pipeline and at runtime (`viewer/src/engine/stretch.ts`); the viewer's switch Stretched shows it for any pose (`docs/DESIGN.md` §11).

### Added
- Poses and clips as data: motion files in JSON (or YAML, as `rig/motion/`) with named joint angles, holds, setups and timed keys, described by `schema/motion.schema.json` and in `docs/INTEGRATION.md` ("Motion files"). Every object has fixed keys and every value one type, so plain Swift `Codable` types read the files: a pose's angles under `angles` (lists on a chain under `chains`), a key as `{time, pose, …}`, a hold's target as `{prop}` or `{pin: true}`, `checkAt`; the repo's YAML keeps a shorter form that the pipeline turns into this one. INTEGRATION gives the Swift types, loading with `JSONDecoder` and setting baked poses and clip frames on `jointTransforms`; the RealityKit check compiles and runs that code on every build. The examples ship as `human-muscle-rig.motion.json`, named in `files.motion` of the metadata: every pose resolved so that `Rig.solve` and `Holds` give the baked pose from it, arms that hang carried as the angles the pipeline found. `pipeline motion <file or folder> [--blender]` bakes such files on the built model, checks them on both models (range of motion, deformation, structures apart, limbs out of the trunk, anchors and props, see-through) and writes the baked poses and clips as JSON, one USDZ per clip and reference renders into `build/motion/` (`docs/DESIGN.md` §15).
- The full body: 257 highlightable structures in four layers (muscles, bones, tendons and fasciae, head) on 76 joints. Hands and feet are real anatomy down to the small muscles; the head is a closed form, because the source has no face muscles.
- Clips `crunch`, `side_bend`, `jumping_jack` and `chin_up`, and 16 static poses including handstand, planche, human flag, both splits, pancake, deep lunge and a hang from a bar.
- Pipeline from checksummed BodyParts3D 4.0 source data to `dist/`: voxel-lattice geometry stage, generators for the muscles the source lacks, a skeleton derived from the bone meshes, harmonic skin weights, baked occlusion and muscle border lines in the palette.
- The pipeline reuses what `build/` holds for unchanged inputs, runs the Blender checks only with `--blender` and then redraws only the shots whose scene changed, and runs independent work in worker processes on half the cores (`--fresh`, `--jobs`). Pipeline runs take turns.
- Rig rules applied when poses are baked and described in the metadata: in-between joints that bend tissue in stages, a shoulder blade that glides on the rib cage and turns up with a raised arm, a collarbone that follows it, and limbs that hang by gravity and rest against the body.
- `rig/limits.yaml`: range of motion per rotation, exported with the joints.
- Exports written by the pipeline itself: GLB, meshopt GLB, USDZ with all clips on one timeline, one USDZ per clip, metadata JSON with schema, default palette. Rebuilds are byte-identical.
- Verification: glTF validator, `usdchecker --arkit`, structure, budget, symmetry, deformation, range-of-motion and contact checks (no structure sinks into its neighbour), and one skinning reference that OpenUSD, Blender's importer, three.js and RealityKit all have to reproduce. Contact sheets compare three renderers on 45 shots.
- `surface` in the metadata: a muscle hidden under a fascia names it, and the normal view lights the fascia with it. Used for the lower back.
- Web viewer: an Anatomy list that pairs left and right, highlight by search, list or a click on the figure, x-ray and isolate modes, clip playback, a Joints tab for posing by dragging colour-coded joint handles within their range of motion, and a Debug tab that shows and copies the exact view for bug reports. IBM Plex Sans and Lucide icons are bundled.
- Web viewer, after the review of the interface (2026-11-16): the Joints tab shows where the selected joint is (height above the floor, left or right of the midline, in front of or behind the pelvis), sets each by slider through the drag solver, and gives every slider its own reset. The default view mode is called Solid; the X-ray opacity goes down to 0, and "Click selects" lets a click in X-ray take muscles and tendons. Search results are split into groups and single structures. A dark theme and a Scene menu with a floor grid and a horizon background are remembered and recorded in the debug state; the verification shots keep the light, plain picture.
- RealityKit checker (`tools/rkcheck`) with offscreen renders.
- Equipment and anchoring: `setups` in the metadata describe equipment as boxes and cylinders, and each setup ships as a GLB and a USDZ of its own (`dist/setups/`) that the viewer and the RealityKit check load, `anchors` name places on the body (the palm that holds a bar), and a pose or clip says with `setup` and `hold`/`holds` what keeps the figure in place. The pipeline solves the root translation of every frame from the holds and bakes it, so the files play as before. Authored in `rig/motion/` (`setups`, `hold`) and `rig/anchors.yaml`.
- Check "anchors and props" (the 15th): in every frame of the written clips and in every pose, held anchors stay within 5 mm of their targets, the body stays out of the props and the floor (8 mm, 15 mm where it is held), and a looping clip ends where it began.
- The first equipment: the setup `pullup_bar`, the pose `chin_up_hang` and the clip `chin_up`, with an underhand grip. The clip pulls the chin over the bar. The reference renders, the web viewer and the RealityKit check show the bar.
- `horizontal` on the upper arm, outermost of its rotations: it swings a raised arm about the trunk's vertical, back behind the body or round to the front, as in the new pose `doorway_stretch`. The other rotations keep their meaning, and the viewer reads an arm back with it at 0 wherever they reach it, and has a "Horizontal swing" slider for it in the Joints tab.
- The figure turns about its root where its holds need it: the root's rotation is solved together with its translation, so hands and feet can hold on the floor at once. New anchors `flat_palm` and `ball` (of the foot), the pose `plank` and the clip `push_up`, in the verification shots.
- Holds solved at runtime: `viewer/src/engine/holds.ts` places a figure by its holds as the pipeline does (root translation and turn, pins, region anchors), held to the pipeline's placement of every held pose and clip frame by a test (`build/verify/holds.json`). In the viewer's Joints tab an own pose taken over from a held pose or clip frame keeps its holds while its joints move, until "Let go"; the debug state keeps them, and "Copy angles" writes them with their `setup`.
- Poses `overhead_elbows_bent` and `overhead_triceps_stretch`, with the arms overhead and the elbows bent, in the verification shots; how far such positions hold in a clip is measured in `docs/DESIGN.md` §9.
- Contacts on the knee, the back and a wall: anchors `knee`, `heel` (with `ball` a flat foot), `toes`, `upper_back` and `back`, `within` for an anchor whose tissue near its point rests on a plane, the setup `wall`, and the poses `half_kneeling_stretch` (stretches rectus femoris of the back leg), `wall_sit` and `glute_bridge`, in the verification shots.
- The clip `handstand_push_up`: freestanding on pinned flat palms, the body leaning forward as it lowers, the elbows kept in, the centre of mass over the palms in every frame; in the verification shots.
- The lighter model for devices that draw the full one slowly: one closed, double-sided surface in one part, every face carrying the cell of the structure beneath it, with hands and feet as smooth forms with separate fingers, on the same skeleton, clips, poses and palette. `human-muscle-rig.lite.glb`, `.lite.meshopt.glb` and `.lite.usdz` sit beside the full files, and `variants` in the metadata describes them (`docs/INTEGRATION.md`, `docs/DESIGN.md` §13).
- Checks of the lighter model, each also run on it: closed 2-manifold surface, see-through (rays that first meet a back face), every cell and patch seen somewhere in the range of motion, the surface following the full model, deformation limits of its own, and a RealityKit check that replaced materials cull no face.
- Checks "roles visible" and "stretch": every render of a shot with roles shows each role in its colour over the share of the picture its geometry expects, in all three renderers and on both models; the stretch stays within bounds in every pose, clip frame and range sweep, has no jumps between clip frames, mirrors with the pose and stretches nothing in the neutral poses. A wrap that flips to the other side of its joint is counted and named, not judged (`docs/DESIGN.md` §11). "highlights visible" now takes in the lighter model's three.js renders.
- Contact sheets also show the six verification shots of the lighter model, after the full model's: Blender, the lighter GLB in three.js and the lighter USDZ in RealityKit; sheets of an earlier run that this one does not write are removed.
- Show-through patches on both models: where a deep structure (iliopsoas, vastus intermedius, gluteus minimus, rhomboids, supraspinatus, erector spinae and others) lies just beneath another, that spot of the covering structure carries a cell of its own that takes the highlight or role of the covering or the deep structure; `patches` in the metadata, `catalog/patches.yaml`.
- A joint per finger bone, `index_01` to `little_03`, and `thumb_03`, so the fingers close round a bar side by side and the thumb round its underside; at its base the thumb also moves out of the palm and turns (`abduction`, `rotation` of `thumb_01`).
- Clip keys that the motion passes without stopping (`{pass: true}` in `rig/motion/clips.yaml`).
- `rotation` on the shin: it turns the shin about its own length as a bent knee does, positive turning the foot outward under the knee, within -30 to 40 (`easy` -25 to 30), so that a squat on feet planted turned out can bend the knees over the feet. A straight knee is locked: the range is the bent knee's, and "limits hold" checks its ends with the knee straight, bent 90° and fully bent. The skin weights are unchanged, so every pose and clip written before is unchanged too. The viewer reads a shin back as both angles and has a "Rotation" slider for it in the knee's box; no drag turns it (`docs/DESIGN.md` §16).
- Web viewer: a Full/Lite switch for the two models (Lite shows Solid only), and the patch rule in its palette.
- Web viewer: the model switch is a control of the toolbar (Full, Lite, Compare). Compare shows both models side by side, the full one left and the lighter one right, in one pose, one selection and one camera, with the joint handles on both halves: dragging one moves both figures. Entering Compare backs the camera off, when a wide pose or its equipment would be cut in a half.
- Design document, licence verification record and integration notes.

### Changed (breaking)
- The finger joints `fingers_01_r` and the rest are gone: each finger bends at three joints of its own and the thumb at three, 76 joints in all. `fingers_01` to `fingers_03` are now chains that set the same joint of all four fingers; a pose or clip that set the old joints sets the chains or the new joints instead.
- Patch cells take faces from their covering structures, on both models: an app that ignores `patches` still paints them in the covering layer's default colour, but its highlights leave those spots grey. Apps that highlight adopt the patch rule (`docs/INTEGRATION.md`).

### Changed
After the review of the trunk slice (2026-11-12):
- X-ray shows highlighted structures solid behind a translucent veil of the remaining soft tissue; before, a highlighted deep muscle was hidden. In RealityKit this takes a second instance of the figure (`docs/INTEGRATION.md`).
- Internal oblique and transversus abdominis are generated as continuous layers; the first version tore them.
- Latissimus dorsi passes below teres major and reaches the humerus in front of it; before, it covered the muscle.
- Thoracolumbar fascia has a clean kite outline.

After the first review of the full body (2026-11-15):
- Standing poses use a relaxed stance with the palms to the body; the rest pose stays the anatomical position.
- Arms hang instead of following the trunk into the body (side bend, lunge, front split).
- The shoulder blade stays on the rib cage with the arms overhead; it used to swing off it.
- Hands and feet were smooth skin shells and are now anatomy.
- Gluteus medius no longer goes through the iliotibial band in the jumping jack, and neighbouring structures sink into each other about half as often: skin weights are evened out over all structures together, and hip and shoulder muscles are no longer cut apart at the joint.
- The head of the humerus no longer comes through the rotator cuff with the arm raised: tissue lying on the humerus keeps the bone's skin weights.
- Rectus abdominis no longer includes a stray piece at the loin; it was the rear edge of the external oblique's sheet.
- The head is a lay figure's, without a face: the smoothed skin it was made of still showed eye hollows, nose, lips and ears.
- The forearm twists along its length when it is turned palm-down instead of collapsing: its tissue follows the radius by its place between elbow and wrist, through two new in-between joints per side. Fully pronated, the smallest muscle keeps 0.75 of its volume instead of 0.13.

For equipment and anchoring (2026-11-16):
- Poses and clips are authored in `rig/motion/`, in as many files as wanted. A pose names another as its `base` (YAML merge keys are gone), and only poses marked `public` ship in the metadata. A clip may list `check_at`, the times at which the skinning checks compare it; without it they take its middle frame.

Rig fixes for the movements an app makes (2026-11-18):
- An arm behind the trunk turns the shoulder blade down; the shoulder rhythm turned it up as for a raised arm (dips, back lever, chest and shoulder stretches).
- The elbow bends fully: at elbow and knee the skin weights are handed to the in-between joints after they are evened out, so pronator teres keeps 0.43 of its volume at 145° instead of 0.34 at 140°, and `chin_up` now brings the chin 4 cm over the bar instead of stopping below it at 120°.
- The radius no longer shows through the middle of a fully pronated forearm: the forearm's tissue turns fully over its far third, where the radius lies furthest from its turning axis (`twist: [0.1, 0.7]`, was [0.15, 0.9]).
- The palm lies flat on the floor under an upright forearm: the wrist bends about a line square to the forearm and parallel to the palm (it lay 20° off square and swung the hand towards the thumb), and back to -100°. `plank` keeps its arms straight, and `plank`, `push_up`, `handstand` and `planche` rest on flat palms; hand angles with `flexion` give another hand than before.

After the owner's look at the chin-up on the bar (2026-11-18):
- At the top of `chin_up` the elbows and forearms stay in front of the chest; they reached 19.5 mm into it. The elbows come forward and down, the shoulder blades are pulled down and the head tilts back, and the chin still clears the bar. A new check, "limbs out of the trunk", fails any limb that reaches into the trunk in a clip frame or pose.

After the owner's look at the handstand (2026-11-19):
- In `handstand` the fingers point to the side the back faces, as in a real handstand and at the top of `handstand_push_up`; they pointed towards the chest. The forearms are turned palm-down, the shoulders stand over the middle of the palms and the hips over the shoulders, the palms flat and the centre of mass over them.

After the owner's look at the deep hip bends (2026-11-19):
- Tensor fasciae latae no longer stands out behind the hip in the front split, deep lunge, half kneel and wall sit: its origin stays on the pelvis and the belly is handed to the thigh along its length (`along` in the catalog), so it shortens in front of the hip. The props check now measures every vertex; it saw the muscle 9.2 mm into the wall of the wall sit.

Attribution (2026-11-19):
- The credit in the metadata, the GLB and the USDZ links the CC BY 4.0 licence and the BodyParts3D archive, so a file passed on alone still carries the full attribution; NOTICE.md gives the same text and the database DOI.

After the owner's look at the lighter model's hands and feet (2026-11-19):
- On the lighter model the fingers are thicker, in proportion to palm and forearm and still apart, and the feet end in one round front without toes that narrows and tapers like a foot's; the webbed, splayed toes looked like a duck's foot. The front of the foot still bends at the ball.

After the owner's second look at the lighter model's feet (2026-11-24):
- The lighter model's feet hint at the toes: five toes where the bones lie, a shallow groove between two of them, a scalloped front and a flat sole; the round front without toes looked like a shoe. Hands and feet take 5,000 of the model's triangles instead of 4,400; the total is unchanged.

### Fixed
- The stretch no longer jumps where a point of a path comes nearer to a joint than the sphere it wraps round: the sphere shrinks to that point instead of the path going straight. Brachioradialis in `handstand`, `plank` and `glute_bridge` measures 1.038 instead of 1.033. The runtime (`viewer/src/engine/stretch.ts`) and the rule in `docs/INTEGRATION.md` follow.
- The grip on the bar: the fingers lie side by side round it instead of winding along it or floating beside the hand, each closed against the bar at its own joints, and the thumb closes round its underside instead of standing up beside the index finger.
- Through the chin-up the hands keep their place on the bar and only turn about it; halfway up they slid 5 cm outward and the little fingers went 8 mm into the bar.
