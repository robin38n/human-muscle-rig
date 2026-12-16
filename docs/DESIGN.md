# human-muscle-rig — design

The decisions (§2) and, per area (§4–42), why the design is as it is, the rules and contracts behind it, what was rejected (so that it is not tried again) and the known limits. The values, steps and formats are the code's, its configuration's and the schema's. A new decision replaces the entry it changes; what was measured is in the commit bodies, and earlier versions of this file are in git (the full record: `git show 20b21a4:docs/DESIGN.md`). The goal and the known gaps: §14. How to run: [README](../README.md). The contract: [INTEGRATION.md](INTEGRATION.md). The viewer: [viewer/DESIGN.md](../viewer/DESIGN.md). Changes: [CHANGELOG](../CHANGELOG.md). Licence evidence: [sources.md](sources.md).

## 1. In brief

- **What:** a grey, stylised male écorché with real, separately modelled muscles, bones and connective tissue, simplified and rigged by script. The head is a smooth form; the source has no face muscles.
- **Scope:** the base, not an exercise library: the model, its highlighting, layers and modes, roles and stretch (§11), the rig with its joints, limits, drivers, holds and equipment, and a few example poses and clips that show and test it (§14). The app makes exercises and their movements.
- **Source:** BodyParts3D 4.0, **CC BY 4.0**, the only permissively licensed whole-body set of individual muscles. The open rigged-muscle projects build on Z-Anatomy, which is ShareAlike.
- **Highlighting:** one palette texture, each vertex's UV on its structure's cell, so an app recolours, hides or ghosts a structure by rewriting texels. One draw call per layer and no custom shaders, on RealityKit, three.js and Filament alike.
- **Formats:** GLB and USDZ from our own writers and one intermediate model, so skeleton, joint order and animation are identical. A lighter model ships beside the full one (§13).
- **Licences:** code MIT, assets CC BY 4.0, one upstream attribution line. **Name:** `human-muscle-rig` ("Open Anatomy" is taken). MakeHuman is out of the main path (no anatomy); Blender processes and renders but never exports.

![BodyParts3D preview](img/bodyparts3d-preview.jpg)
*Preview renders of the raw 4.0 source data: front, back with the latissimus dorsi gap, and the skin surface. Contains BodyParts3D, © The Database Center for Life Science, CC BY 4.0.*

## 2. Decisions

**D1, the six missing muscles.** Release 4.0 lacks rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum and multifidus. Release 3.0 has them, but its README and file headers still say CC BY-SA 2.1 JP (sources.md).

- **Chosen, A:** build on 4.0 and fill the gaps by script. The abs are carved from the external-oblique sheet, which carries the six-pack relief; the lats and the four deep muscles are generated over what lies beneath them. The assets stay unambiguously CC BY 4.0, at the cost of plainer generated lats.
- **Rejected, B:** use 3.0 and rely on the licence page. A licensor who disagrees forces a relicence or a rebase, and 3.0 and 4.0 differ everywhere, so they do not mix.
- **Rejected, C:** accept ShareAlike (3.0 or Z-Anatomy), which buys nothing A cannot reach.
- 3.0 stays out for good (owner).

| Decision | Outcome |
|---|---|
| D2 name | `human-muscle-rig` |
| D3 copyright line | Robin Neubauer |
| D4 minimum iOS | iOS 18 for the integration notes; the assets need nothing newer than iOS 15 APIs |
| D5 lighter model | One simplified model for recent phones (A15-class GPUs and newer), no further variant: at most 45k triangles, one mesh, material and draw call, opaque, no x-ray, the same palette; GLB ≤ 2.6 MB, meshopt GLB ≤ 0.65 MB, USDZ ≤ 3.0 MB, the USDZ without the timeline (§24) within the same 3.0 MB. The owner raised the first budget for §23's cut and for the pike push-up clip with room for one more of its size (§32). The main training groups stay separate structures; deep muscles show as patches; the fingers stay, simplified. Built beside the full model (§13). |

## 3. What the research established

- The BodyParts3D licence page has said CC BY 4.0 since 2025-02-27; the mesh headers still carry the old ShareAlike text (sources.md). Z-Anatomy is CC BY-SA 4.0 with NonCommercial parts; no project looked at ships permissively licensed rigged muscles; MakeHuman is CC0 without muscles or skeleton.
- The 4.0 meshes are closed once duplicates are welded; the musculoskeletal subset has 3.05 M triangles, so heavy simplification is needed.
- RealityKit loads no glTF on iOS. A USDZ authored with `usd-core` passes `usdchecker --arkit` and plays in RealityKit with skeleton, skinning and animation: one animation per file, sliced from one timeline or posed by `jointTransforms`, played on the rig entity. Blender's exporters are not byte-stable.
- Design for at most 4 influences, 254 joints (Filament), about 100k triangles on a phone, and no vertex colours in RealityKit.

![Three renderers](img/three-renderers.jpg)
*The same shots from the reference renderer, the GLB in three.js and the USDZ in RealityKit.*

## 4. Design

### 4.1 Model

One skinned mesh in four layers on one skeleton, each layer one primitive and material; the structures and their layers are in `catalog/structures.yaml`.

- **Structures** are the units an app highlights, with stable IDs, merged or split to match training vocabulary (deltoid, trapezius and pectoralis major keep three parts; erector spinae and the small muscles of hand and foot are merged; no face or eyes).
- **Palette:** V carries baked occlusion and border lines, so muscles read apart without runtime AO. 4-px cells stay exact under bilinear filtering.

### 4.2 Rig and skinning

- **Joints** (`rig/joints.yaml`): centres and axes come from the bone meshes and are in the metadata, so apps pose in anatomical angles.
- **In-between joints** take a share of their joint's rotation so a large bend happens in stages; along the forearm the tissue is handed to them by its place, so it twists with the radius. The shoulder blade glides over the ribs about a joint inside the chest, and the collarbone follows (§9). These rules are applied when poses are baked and stated in the metadata for apps that pose by hand.
- **Soft tissue** weights come from one volumetric field diffused from the bones, restricted for some structures to the joints they attach to (`joints`) and evened out, so neighbours move together instead of interpenetrating. Exceptions in the catalog and `rig/joints.yaml`: `along` (by place along the structure, §12), `outward` (by distance from the joint, §25, §29), `cut` (by place along the bone, §31), `hold` (a bone keeps its tissue, §9, §25).
- **Range of motion** lives apart from the rig in `rig/limits.yaml` (`easy` and `limit`) and is exported with the joints.
- **Rest pose:** BodyParts3D's anatomical position.

### 4.3 Animation

Poses and clips are motion files (§15): joint angles, timed keys, easing, baked at 30 fps with the shoulder rhythm, hanging limbs (`hang`), the root placed on the floor or on its holds (§10, §12), and limbs that reach (§17, §27). No mocap: the common libraries are not redistributable (Mixamo) or non-commercial (AMASS). Examples are demonstrations and fixtures (§14); apps make their own (INTEGRATION "Your own poses and clips").

### 4.4 Deliverables

Release assets in one flat folder, each file prefixed `human-muscle-rig.` (§24), listed in README's `dist/` table and INTEGRATION "The files". SemVer on the contract: major for changed IDs, joint names, rest pose or palette layout; minor for additions; patch for mesh and weight fixes.

### 4.5 Pipeline

The stages are those of `pipeline/__main__.py` (README "Run it"); `verify` is §4.6, `motion` §15, `space` §22, `closeups` §23.

- **What rebuilds:** a kept result holds the record of what making it used (`trace.py`): the pipeline's functions that ran (`sys.monitoring`), each by its syntax tree without docstrings, so that comments and formatting count for nothing, a module's own top level as one more piece, and the files read (an audit hook on `open`), by content. It is made again when a piece or a file of its record changed, and only then: an edit to a function the work never ran leaves it. The work is recorded in a process of its own from before it imports its code, since a value an earlier piece of work left in memory would feed it without running, and so without a record; worker processes record what they run and hand it back. Whoever takes a kept result is recorded as reading its file, not the code that made it, so code that is rewritten and gives the same bytes rebuilds nothing after it (the geometry's `.npz` and the models' pickles come out byte for byte the same from the same values). Kept this way: the geometry, the full and the lighter model (`cache.kept`), the stages of `all`, and outside this repository whatever runs `pipeline motion` under `trace.recording`. Not seen, and so in no record: environment variables, the clock, what a subprocess reads (its command is named; its inputs are files the caller reads or names), and a C library that opens a file itself. The smaller stores (the see-through rays, the stretch ratios, a render) keep a key of their inputs and of the source of every module their code imports (`cache.sources`). Rejected: keys from the source of every imported module for everything (an edit of a comment rebuilt all, and so did an edit to a function nothing kept had run); recording in the process that also ran other work (a memoized table is read once and feeds every later result).
- **Stages taken whole:** `all` keeps a stamp per stage in `build/stages/` (`stages.py`: build, render, runtime, verify) with the record of what the stage used and the hashes of the files it wrote. While both match the repository as it is, the stage is not run; a reused build writes only `build.json` and the sums anew. The build runs in a process of its own and leaves its models and clips in `build/release.pkl` for the renders and the checks, which run in the command's process in one recording (each one's record holds all that ran there up to its end) and read what the build wrote by content: a build that runs again and writes the same leaves them standing. `runtime` runs no pipeline code on the files it judges and keeps the hash of what it reads. Only checks that all passed, and checks outside Python that did not fail, are kept.
- **Work is done once where it repeats:** frames that pose the body alike are measured once (`rays.measure_postings`, in the build and in `pipeline motion`), and the checks and the record of the examples (§36) share what they measure per frame (`checks.body.once`: deformation, crossing, limbs and follow).
- **Beside each other:** `pipeline motion` casts only the rays see-through counts, the 8 of 14 directions an app views from (§36); the build casts all 14 for the faces seen (§13.1) and keeps them in `build/verify/see-through.npz`. It runs the rays and then the stretch in their worker processes in one thread beside the other checks, which take their results at their own place in the report. `runtime` reads only `dist/` and `build/verify/`, so `all` runs it in a thread beside `render` and the checks of `verify`, which wait for it before "highlights visible", the first check that reads what it wrote. The three.js skin check takes a frame's positions as one `Float64Array`, as Playwright passing every vertex as an array of its own took most of its time. `runtime` builds the viewer once for its five tools (`VIEWER_BUILT`), which otherwise build it each.
- Blender does mesh processing, reference renders and the import check, never export: our writers give byte-reproducible files and one skeleton definition.
- The archive serves about 45 kB/s and forbids heavy load, so builds cache locally; at publishing the source zip could be mirrored as a release asset (CC BY allows it).
- Latin and English names are curated and cross-checked against Wikidata by FMA ID; German is curated (Wikidata covers under half).

### 4.6 Verification

Standards: glTF validator, `usdchecker --arkit`, JSON Schema. Runtime truth: `tools/rkcheck` (joints, clip ranges, parts, the Swift recipes, offscreen renders) and the viewer in headless Chromium. Skinning: a numpy reference against UsdSkel, Blender's glTF import and three.js, to 0.5 mm (the compressed GLBs also by a rigid shift of the whole figure, to 1 mm, §36). Contact sheets of every shot from Blender, three.js and RealityKit, looked at before the owner sees them. Two builds give identical hashes.

The checks (`pipeline/checks/`, a module per area, run by `verify.py`) judge every authored pose and clip frame, on both models where they apply. Their limits are constants of those modules; the reasons for them are in these sections:

| Check | § |
|---|---|
| deformation | 9, 13.6, 36 |
| limits hold: each rotation at its ends | 9, 16, 29 |
| structures stay apart (full) | 9, 36 |
| limbs out of the trunk (full) | 10 |
| anchors and props | 10, 28, 42 |
| grip on a bar | 30 |
| stance | 17 |
| balance | 20, 41 |
| bands | 40 |
| see-through | 13.7, 36 |
| lighter follows full | 13.6 |
| closed 2-manifold (lighter); cells and patches seen | 13.7 |
| highlights visible; roles visible | 8, 11 |
| stretch | 11 |
| colours read clean | 19 |
| outlines smooth | 23 |
| budgets | 4.7, D5 |

### 4.7 Budgets

Full model: `files.BUDGET`; the first targets (120k triangles, GLB 8 MB, meshopt 3 MB, USDZ 12 MB) are not binding (owner, §8). Lighter model: D5.

## 5. Rejected alternatives

| Alternative | Why not |
|---|---|
| Z-Anatomy and its derivatives | CC BY-SA 4.0 with NonCommercial parts |
| MakeHuman skin with painted muscle regions | no real or deep muscles, no bones |
| SMPL family, MyoSkeleton, Mixamo, DAZ | non-commercial or not redistributable |
| Visible Human segmentations | partial body, raw scan surfaces |
| Blender's USD and glTF exporters | one action per USD export, rest pose from the current pose, not byte-stable |
| glTF→USDZ converters | lose joint names or skinning, or are unmaintained |
| a glTF loader on iOS (GLTFKit2) | single maintainer, binary dependency, no morph targets |
| one mesh or material per muscle | about 150 draw calls per frame |
| vertex colours or custom shaders for highlights | unreliable in RealityKit; per-engine code |
| Draco | heavier decoder, no animation compression |
| corrective blend shapes | §9 |

## 6. Risks

Deformation at the ends of the ranges (what still fails: §14 item 8, INTEGRATION "Known limits of a pose"); the palette on a physical phone (4-px cells are exact under bilinear filtering; the device check is the app's); slow authoring of movements (apps pose from the metadata); the upstream archive (a checksummed cache, a mirror at release).

## 7. Retired: see 8.

## 8. Geometry, weights, shading and x-ray

![The trunk slice in the web viewer](img/slice.jpg)

- **Geometry:** soft tissue is partitioned on one voxel lattice and re-meshed, not simplified mesh by mesh: neighbours tile without gaps, and generating a muscle is a voxel operation.
- **Weights:** structures are limited to the joints they attach to, and surplus influences fold into neighbouring joints of the skeleton instead of being renormalised: the shared field alone tore the belly (six joints, four influences).
- **Shading:** the palette bakes occlusion and a darker line where two muscles meet (§23).
- **X-ray** draws highlighted structures solid in the viewer, the reference renders and RealityKit (there by a second instance), and "highlights visible" requires every highlighted shot to show its highlight in every renderer. Isolate in RealityKit needs a separate opacity mask; clips play on the rig entity (INTEGRATION).
- **Generated muscles:** internal oblique and transversus are layers of constant thickness under the external oblique; the latissimus ends below teres major, with a band to the humerus as its tendon. A structure may name a `surface` that lights up with it in the normal view (the erector spinae names the thoracolumbar fascia over it).
- The owner accepted route A and the generated lats on the trunk slice that went through every export and check first; the 120k triangle target is not binding.

## 9. Shoulder, weights and body

- **Shoulder:** the blade turns about a point inside the chest, behind the part of it on the ribs (about its joint with the collarbone it swung 11 cm off the ribs). The collarbone has no rotations and follows the acromion. The rhythm takes off twice how far the arm points behind the shoulders' plane, so an arm raised behind the trunk turns the blade down (past 90° of extension it comes back up, §38).
- **`horizontal`:** the upper arm's outermost rotation, about the trunk's vertical, −45 to 90, so an arm held out and swung back is one angle (with `flexion` outermost it took three). Past 90 across the chest the arm comes round twisted, so that way is flexion's.
- **Weights:** tissue within 12 mm of the blade is fixed to it unless another bone is nearer; weights are evened out over all structures and bones together (one by one, neighbours sank into each other); limbs that merely touch exchange none except within `joined` of the shoulder (6 cm) and hip (10 cm); the humerus holds the tissue within 2 mm, fading to 6 mm (or its head came through the cuff); below the elbow the tissue is shared between ulna and radius by its place along the forearm (`twist: [0.1, 0.7]`; the nearer bone crushed the flexors). The left mirrors the right.
- **Body:** hands and feet are the source's anatomy; the head is the rounded hull of the skin round skull and jaw, without the face, in the muscle grey. Closed gaps: larynx, trachea, pelvic floor, the patellar ligament (carved from rectus femoris), sheets thinner than a voxel, the iliotibial band laid against the skin.
- **Folds** (§14 item 8) are the flipped triangles at the front of the armpit, more with the blade gliding overhead (behind the knee they are fixed, §31). A fold forms where tissue at distance r from the pivot turns by θ over a hand-over shorter than θ·r; in-between joints split θ but do not lengthen the hand-over. Arms overhead with the elbows bent pass as poses, and a clip's frames are judged as poses (§36). Tried without gain: more in-between joints at knee, shoulder or blade; sharper hand-overs; other `joined`; a smaller rhythm (the blade too stiff); helper joints pivoting at the crease (shorter r on one side, longer on the others); the swing and twist split of the humerus (a third fewer flips overhead, but the bone turns inside its tissue, and holding the tissue shears it); corrective shapes (they need targets solved with neighbours, a driver evaluated every frame and morph targets in both formats; Delta Mush per structure doubled the crossings).
- **Ribs under the shoulder blade** (known limit): ribs come through the intercostals by up to 12 mm, as these take 15–47 % of the blade's weights through the shared field. Rejected: intercostals rigid with the ribs, ribs holding their tissue, more evening out, `joints: [spine]`.

## 10. Equipment and anchoring

- **Setups** (`rig/motion/setups.yaml`) are shipped as files of their own (§24). Baked into the figure, all clips' props would show at once, the RealityKit one-model check would fail and the picker would hit them. Props stand still, except rings, which move and turn with the hands that hold them (§40).
- **Anchors** are in `rig/anchors.yaml`; more in §12, §28, §30.
- **Placement:** the root translation is the least-squares fit of the held anchors to their targets (`pose.placement`); where a hold stays unmet the root turns too (§12); directions no hold fixes keep the previous frame's. Baked, so every runtime plays the same. Without holds, the lowest of every third vertex goes on the floor.
- **"Anchors and props"** reads the clips back from the GLB and holds from the metadata, so it judges what an app gets, at every vertex (`HOLD_LIMITS`, §4.6), and from the prop's side as well (§42); a hand must lie within the prop's extent, and an ending hold must be met where the next begins.
- **`hop` and `lift`** do not combine with holds (§14 "Not pursued").
- **The chin-up** (`pullup_bar`: a bar 28 mm thick at 2.30 m):
  - the knuckle line lies 24° off square to the forearm, so the wrists bend to the thumb and the arms come in;
  - each finger bends at three joints of its own, about its row's line turned square to the bone it moves, so it bends in its own plane (bent as one row about the knuckle line they wound round the bar like a screw; owner); `fingers_01` to `_03` are chains that give a row one angle;
  - the thumb has `thumb_03`, hinges square to its bones, and `abduction` and `rotation` at its base, so its pad faces the bar;
  - elbow and knee hand their tissue to the in-between joints after the evening out (pronator teres 0.34 → 0.49 of its volume at 140°, at the price of a sharper crease); shoulder, hip and the forearm's twist do not, as they distort more that way;
  - "limbs out of the trunk" exists because the forearms lay 19.5 mm in the chest unseen by "structures stay apart", which follows only surfaces facing at rest;
  - blade and arm slerped apart leave the keys' path (the hands slid 49 mm), so `chin_up` passes a key halfway (`pass: true`: keys between two stops share one ease on a Catmull-Rom curve of slerps). Rejected: interpolating arm with blade (it changes every clip), a stopping key (the hands halt);
  - a neutral grip passes the deformation check, but this bar would press 12 mm into it.
- **Open:** arms interpolated with their blades in every clip (the floor clips would need refitting).

## 11. Roles and stretch

Muscles and tendons in roles, several at once: `drives`, `assists`, `holds` (the steps the research found defensible) and `stretched`. Which muscles work is the app's input; how far a pose stretches each, the base computes. The rules for apps are in INTEGRATION "Roles: activated and stretched" and "The stretch of a pose".

- **Roles** are a convention, not data: the app paints the cell (and in the normal view the `surface`) in the role's colour; one role per structure, the first of drives, assists, holds, stretched. Colours (`viewer/src/engine/roles.ts`): a deep orange, an amber, a clear yellow, and blue for stretched, found by searching sRGB for the set whose closest pair lies furthest apart in OKLab for full colour vision and both red-green colour blindnesses; a test keeps them apart from each other, the highlight red and the grey.
- **Intensity** 0–1 runs in sRGB from a light colour to the role's own. The activation roles share one light colour (a pale lemon): they differ only in lightness for red-green colour blindness and the yellow lies by the bone colour, so no lighter colours of their own stay apart from bone and grey. So at one intensity a stronger role is darker, the roles meet at 0, and a weak driver can look like a strong assistant. A patch takes the strongest role of its structures, then its highest intensity (§13.2).
- **Attachments** are where a structure lies on bone at rest (`pipeline/stretch.py`). A table there drops bones that nine structures only lie on (contact cannot tell lying from attaching where bones glide or crowd).
- **Wrap:** the rule is INTEGRATION's. It is continuous because a rule that switches from the short way to the long way at once jumps (by up to 56 %; a wrist flexor stretched only at the top of a push-up), while the way via the side alone holds a path to its side where nothing holds it. The owner chose to make it continuous before any release fixed the ratios. Rejected: the joint's rotation added to a rest angle (wrist flexors shorten with the wrist bent back); a blend reaching further behind; the segment's nearest point as the side (a hinge carries it off the arc). Straight lines without a wrap lengthened the triceps only 2–4 % at a bent elbow.
- **Threshold** `stretch.threshold` = 1.045: halfway between the most a neutral pose lengthens a structure (1.039, the supinator in `stand`) and the least a known stretch needs (1.049, the back leg's psoas in `deep_lunge`).
- **Known limits:** paths are lines, so a fan-shaped muscle is one line from the far end of its origin; a long structure stretches less as a whole than in its most stretched part (the erector spinae, sacrum to skull); rectus femoris stretches only with the knee bent; the source's biceps short head ends on the humerus, so the elbow does not stretch it; the rest pose's fully turned-out forearm makes turning it in lengthen the supinator; ratios compare a structure only with itself; a path ending near a joint's axis (flexor carpi radialis at the wrist) lands in the blend, and tendons held in a groove would need the way via the side, which the attachments cannot tell.

### What the example poses and clips use

`rig/usage.yaml`: example data from the literature with its sources and a confidence per entry. Prime becomes `drives` (in a held pose, what carries the load), Syn `assists`, Stab `holds`. Measured intensity (%MVIC / 100) only where one study measured several muscles of the exercise on one scale (the chin-up); otherwise derived: drives 0.8, assists 0.5, holds 0.3, the middles of the conventional bands, scaled where a study bounds the exercise (plank and glute bridge under 45 % MVIC). EMG gives no order within a role, so the data does not say how hard an exercise is. Confidence is low for the jumping jack, the wall sit and the human flag. The table is the project's own compilation.

### Checks of the roles and the stretch

- **Roles visible** (`pipeline/checks/colour.py`): judged by hue, as light darkens and highlights whiten without moving it.
- **Stretch** (`pipeline/checks/lengths.py`): bounds 0.25–2.5 catch a path looping round a joint or on a wrong bone.

## 12. Pivoting on hands and feet

- **Turn:** where §10's translation leaves a hold more than 1 µm off, the root's rotation is solved with it; directions no hold fixes keep the previous frame's turn. Files a translation meets stay byte-identical.
- **Anchors** (`rig/anchors.yaml`): regions take every vertex, as a sample does not mirror.
- **Pins between keys** over-determine the root and hold only while the pose keeps the distance from hands to feet; joints interpolated one by one drift, so such clips fit their keys together (and limbs reach, §17, §27).
- **Wrist axis:** a vector in `rig/joints.yaml`, square to the forearm and to the palm's normal; the axis across radius and ulna lay 20° off and rolled the palm. Rejected: keeping it as the coupling of extension with radial deviation (that coupling is a path through `deviation`; a fixed oblique axis rolls the palm). Extension reaches −115 (§39). The forearm keeps its carrying angle whatever its twist, so a flat palm under a straight arm sits about 3 cm outside the shoulder.
- **Contacts** (`poses_floor.yaml`, `poses_contacts.yaml`, setup `wall`): the angles with decimals are fitted so that every hold is met without a turn. A flat foot under an upright shin takes 1.5° of dorsiflexion; the knee's axis is not square to the thigh; toes tucked under a kneeling leg cannot lie flat, so the half kneel lays the foot pointed.
- **Tensor fasciae latae** is handed from pelvis to thigh along its length (`along: [0.2, 0.6]`), not evened out with its neighbours nor they with it; on the thigh alone its origin left the pelvis. Rejected: later hand-overs, the angle from the hip, evening with neighbours (it lost its volume). The look is accepted (§14 "Decided").
- **Handstand push-up:** known limits: elbows nearly straight back (a flat palm lets the forearm lean only towards the fingers), shoulders open to 161° at the top, no key halfway (a key stops the motion).
- **The squats the owner rejected:** free feet turned out and slid; planted feet let the knees fall 18 cm inside, as the foot stands 25° outwards of the knee's hinge and the shin had no rotation (§16). The owner's reference: a real bodyweight squat, feet about shoulder width and a little out, knees over the feet, back straight and leaning, arms in front (§17).
- **Open:** elbows turned out over flat palms; a forearm that lines up with the arm when turned palm-down.

## 13. Lighter model and show-through patches

The owner's requirements: no surface that is never seen, but never a hole; a highlighted structure or one with a role shows its colour wherever it is seen, in untested poses too; "never seen" is judged over the range of motion.

### 13.1 Recipe: one closed surface instead of culled meshes and a core

The lighter model is the outer boundary of the body's solid, each face carrying the cell of the structure beneath, so whatever a pose opens shows the structure in front. Rejected: culling the full meshes to the faces seen, with a core behind (more triangles for the same look). The range of motion used for "seen": each rotation at both limits and halfway, and 46 combined sweeps (hip with spine and knee, shoulder with blade and elbow, forearm, wrist with fingers, ankle with toes, neck with spine, trunk twist and side bend; `rays.sweeps`).

### 13.2 Contract

INTEGRATION "The lighter model and patches" and the schema hold it. Patch colour in the normal view: the highlight of the covering or a deep structure, else the strongest role among them at its highest intensity, else the covering's own paint; in isolate and x-ray a patch copies its covering. A patch cell lies in its covering layer's range, so an app that ignores `patches` looks as before but leaves patch spots grey when it highlights. The lighter model has the normal mode only (alpha would cut holes) and is double-sided, so a fold shows its colour, not a gap. Adding it was a minor version.

### 13.3 Catalog

- No keep, merge or drop decision: every structure keeps its cell wherever it reaches the surface.
- [`catalog/patches.yaml`](../catalog/patches.yaml) is append-only. Cells are written down, never computed, so a mesh fix cannot renumber them. Pairs found but not listed are named, not drawn (`patches.unlisted`, §14 "Decided").
- Depths: iliopsoas 90 mm (owner), piriformis and the hip rotators 60 mm (under the thick gluteus maximus), the rest 40 mm. The erector spinae entry comes last, as the rhomboids and splenius lie on it.
- Cells: the muscle range 334–383 is used up; free are 404–479 and 489–495. Retired, never reused: 338, 358 (§19), 398, 400 (below). `hand` 485 and `foot` 487 (`shell`, `variants: [lite]`).
- **No patches on the iliotibial tract:** the deep muscles' roles showed as jagged islands in its white band. The thoracolumbar fascia keeps its patch, since the erector spinae lights it by `surface` in the same role.
- Left out: subscapularis (it would show off its place), the deep forearm muscles (their groups light up anyway), coracobrachialis, scalenes, levator scapulae (on the surface), quadratus lumborum (under the erector spinae), popliteus.

### 13.4 Geometry of the lighter model

`pipeline/lite.py`, cached in `build/lite.pkl`. The owner's rule: everything at the level of the muscles, nothing over them, so hands, feet, head and fat add no volume.

- **Solid:** fingers are round cones as wide as their bones plus 2 mm (thinner looked scrawny). The toes are hinted, one form per toe joined lower between them (no toes looked like a shoe, the bare structures like a duck's foot); grooves narrower than the decimation keeps and toes drawn together were rejected. The front of the foot keeps the toes' weights as one. Crevices under 7 mm close (decimated, they fold into notches); cavities deeper than 25 mm that see little skin are filled; a 2.5 mm gap is carved where a limb touches the trunk or the other leg beyond `joined`.
- **Surface:** decimated by Blender with symmetry to 33,000 triangles and hands and feet to 5,000 of their own (in one pass the fingers gave theirs away); notches relaxed.
- **Shade:** occlusion of the lighter solid; lines from its own cell borders (the lattice's mottled thin sheets).

### 13.5 Patches on both models

In `pipeline/patches.py` a covering face shows an entry where a ray along its smoothed inward normal meets a deep structure within `depth_mm` before any bone, averaged into whole regions (§19) and cut along the outline (§23). On the full model only faces within 2 mm of the free space round the body count, with cavities closed where skin interior more than 25 mm deep sees no skin. Rejected: depth alone (it closed the fat over the groin and lost the iliopsoas there) and a flood from outside (it counted the trunk wall's inner face). In the normal view the full model then shows what x-ray shows; on the lighter model every face counts. The iliotibial tract carries no patches (§13.3).

### 13.6 Skin weights

The full model's chain at the lighter vertices (`pipeline/lite.py`). The nearest full-model vertices' weights deform the same. Distortion is about twice the full model's and flips about the same, because one surface stretches over armpit and groin where the full model's muscles pass through each other. The owner set the limits from the first build with a quarter in hand (`verify.LITE_LIMITS`, `LITE_JOINT_LIMITS`, `SEE_THROUGH`, `surface.FOLLOW`; the shares since by what shows, §36); no volume per structure, and the sweeps' see-through is reported, not limited.

### 13.7 Exports, checks, viewer

- The patches are cut into a copy of the full model. Placement, stretch paths and the holds fixture use the uncut model, whose border copies would join the floor sample and bone contacts.
- Every check runs on both models except "structures stay apart" and "limbs out of the trunk", which need separate structures; those, the deformation and "limits hold" judge the uncut full model. RealityKit check 12: a replaced material culls back faces unless `faceCulling` is none; masks take patch cells with their covering.
- Faces only in the carved gaps show the nearest seen cell; scapula, supraspinatus, subscapularis and gluteus minimus are `variants: [full]`.

### 13.8 Retired.

### 13.9 The owner's decisions

One closed surface; double-sided, with limits of its own from the first build; the iliopsoas patch at 90 mm; superficial bone keeps its colour on the lighter model; the toes hinted; hands and feet as smooth forms with separate fingers; apps that highlight adopt the patch rule.

## 14. Goal and known gaps

The owner's goal: an open-source, fully riggable body model in two styles, the detailed and the lighter one, ready for an app or any other application to model movements and poses with. It does not come with every pose; a user defines poses by setting its parameters.

- **The parameters are the interface:** joint rotations within their limits, holds and equipment, and how they are set, stored, exchanged and checked, count for more than any pose in the files.
- **Examples are demonstrations and fixtures,** added where a function has none to show or test it; a catalogue of movements is not a goal.
- **What a user can set has to hold** over the ranges the limits allow. What a measurement over the range shows to fail broadly is fixed or documented as a known limit (INTEGRATION "Known limits of a pose").
- **Both models stay in step,** with every function and check on either.
- **Open source:** a stranger can use the model from the release files and docs alone. The repository is public; 1.0.0 is its first release (2026-12-05).

### Known gaps

What is known to be missing or unchecked today. Item numbers stay as first given and are not reused; an item not listed is done.

| # | Gap | Today |
|---|---|---|
| 8 | What the pose space (§22) finds failing. Known limits: adductor brevis bent 150° and turned 60° out (§31); the fold in the crease of the hip with the thighs level (§31; a squat to that depth passes as a clip, §36); coracobrachialis and the deltoid at the far corners of the arm's box (§35); the lateral deltoid at 0.29 and 0.26 of its volume (limit 0.3) with the arm opened past 100° or over the head and behind (§36, §38); seated with the soles together and the hips folded to 127° and 57° out (see-through 0.187 %, limit 0.16, §36); the lighter model's shoulder; the blade tipping forward (§29, §38). Failing where limbs combine or in single cases: the armpit's folds with the arms overhead (§9), ribs under the shoulder blade (§9), pronator teres at a neutral grip with the elbow bent (§10), the gap between thumb and palm on a bar, toes tucked under a kneeling leg (§12), the kneecap shifting as the shin turns (§16), flexor carpi radialis with the wrist bent back (§11). | The arm fails in 2.3 % of what a body reaches at `easy`, 18.3 % at `limit`; the map (§22, §35) was measured with the limits before §36 and is not run again. The deltoid handed over by distance (§35) was rejected for the squat's crossings over a clip's 2.0 %, which §36 raised to 3.5 %; it has not been measured against 3.5 %. |
| 16 | The Android recipe run once. | Written from the documentation (INTEGRATION) and never run. |
| 33 | The reach solver's own jumps (§37). | Where a frame's own arm is far from any that meets its hold the nearest solution can switch (upper arm and radius 85° and 89° in one frame of a fixture), and where root and limbs start being solved together the joint solve finds another optimum (a forearm 7.9° in one frame of a clip of the ports' data); three ways round it were tried and dropped (§37). A jump does not travel across the floor. A hand or foot taken again by a limb that reaches gets to its target in the key's frame, not on the way to it. |
| 34 | Rings let go or taken within a clip, feet in the rings; a band that is slack, a loop, round something, with both ends on the body, or that carries part of the weight. | A ring may move while one hand holds it from a clip's first key to its last, on the sphere of its taut strap (§40). An open hand did not get off a ring held overhead without its fingers passing 15 to 21 mm through the tube, by any of four ways tried. A band is one taut strand from equipment to the body and holds nothing; whatever else a file asks is refused by name (§40). |
| 37 | What the balance on equipment (§41) leaves out. | Not counted: how far friction holds and the turn a fist holds on a bar (the 75 mm stand in for both), a ring's strap that leans, whether muscles could hold a pose. A pose or key can be placed by gravity (`plumb`, §41) where its holds leave one level turn free; clips on rings are untested with it, and the viewer's Joints tab and clip maker neither set nor keep it. A body held by `body` on a box rests on its lowest point wherever it lies, so with a leg beyond the box's end it comes to rest on that leg, off the box; `back` holds it there. The distance off a long thin support reads too little beyond its corner. A frame that its momentum carries is judged as one body of the frame's shape, and an eased clip is not exact physics: its speed is about right, its acceleration is not. |

### Not pursued

- More example poses, clips and props from a catalogue of movements: which movements an app shows is the app's.
- Data per exercise: `rig/usage.yaml` stays example data for the roles.
- `hop` and `lift` with holds (§10); clips that travel are in (§33, §37).

### Decided

- **The viewer by hand** (31): the owner tried the trackpad and the keys and found nothing; a problem comes back as a report. VoiceOver stays untried (viewer/DESIGN.md).
- **Poses set by hand** are the model's use: what a measurement over the range shows to fail broadly is fixed or documented; single odd results of dragging get no effort (CLAUDE.md).
- **Limits** (owner): a move that works and looks right is not to fail on a limit set too tight, and a later run must be able to tell that nothing broke. A limit moves only on a measurement and renders looked at; the examples' measured values are recorded, and a test fails when one gets worse (§36). The see-through check judges from the directions an app's camera reaches, 15° below to 60° above the horizon; the compressed files' skinning check measures the rigid shift of the whole figure (1 mm) apart from the deviation left (0.5 mm) (§36).
- **Rings and a band** (owner, the band with caution, as it stretches): built with the band kept narrow, one taut strand that holds nothing; every other case is refused by name, none drawn by guess (§40).
- **Balance on equipment** (owner: figures on a bar looked weightless): judged at rest and moving, at most 75 mm off a bar or ring, set on renders of hangs and supports (§41).
- **Motion files** must be valid for Xcode and Swift (owner; §15).
- **The wrap** is continuous (§11).
- **Unlisted patch pairs** stay undrawn: each covers 20–75 faces, several pair structures that only lie near each other, and every patch adds cells to the contract; the check names them, so one can be listed when an app asks.
- **Tensor fasciae latae** in front of the hip is accepted (§12).
- **The reference runtime** stays in the viewer, not a package, until the release.
- **Publishing** (15): the repository is public since 2026-11-28, with its whole history, and released as 1.0.0 on 2026-12-05; a later release and a hosted viewer are the owner's word. On GitHub it has no wiki and no project board (owner: a wiki is needless upkeep); its social preview is `docs/img/social-preview.jpg`, the banner's figures at 2:1, set by hand in the settings.
- **Deep muscles in In use** keep showing through the muscles over them by patches, on both models (owner; §19).
- **The squat's depth** is the owner's: the hips 14 cm above the knees (§17). A squat to thighs level passes as a clip (§36).
- **The lighter model's budget:** GLB 2.6 MB, meshopt GLB 0.65 MB, USDZ 3.0 MB (owner; D5, §32), so that the pike push-up clip is released with room for one more of its size.
- **The package manager** (owner): pnpm stays, as a change would bring no benefit; nothing needs a feature only pnpm has, and a stranger installs it by hand, as Node 25 and later ship no corepack.

## 15. Poses and clips as data

- **Format:** JSON is the public form ([`schema/motion.schema.json`](../schema/motion.schema.json), INTEGRATION "Motion files"); the repo's YAML keeps the short, flat form, which reads well with comments and is what Copy angles writes. `pose.load` reads both, `pose.public_form` and `short_form` convert, and JSON must be in the public form, so that every JSON file the pipeline takes is one Swift reads. Rejected: the YAML in the public form; the short form in JSON.
- **Swift:** synthesized `Codable` needs fixed keys and one type per value, hence `angles` and `chains`, keys and targets as objects, `checkAt`, and `public` in the YAML only; unknown keys are ignored, so a new keyword is an optional property.
- **The examples** ship as `human-muscle-rig.motion.json` (`files.motion`), not in the metadata (another form for keys, templates loaded with the contract, two schemas). `hang` is the pipeline's alone (it needs the body to rest against), so an example carries its result as angles; `pass` stays on the keys (`Motion.sample`, the runtime's `sample`).
- **`pipeline motion <file or folder> [--blender] [--out]`** reads the files on top of `rig/motion/`, bakes, checks and renders only what they define into `build/motion/<stem>/`, never `dist/`, with the release's checks and limits except "limits hold" and "cells and patches seen", which judge the model. It runs in two halves (`bake.py`): `solve` places and bakes and writes `baked.json`, `motion.json` and the clips' files, `judge` checks and renders. `hand_on` writes what the first hands the second (the models by name, in the same bytes for the same values) and `taken` reads it, so that a caller that keeps results can run each half in a process of its own (§4.5) and leave the checks standing when the first half runs again and hands on the same.
- **Judging a clip** takes work linear in its frames, most of it the rays from outside, then the stretch. The stretch poses a frame once for all its paths and the rays measure frames that pose the body alike once (§4.5); nothing is thinned out, and `tests/test_stretch.py` and `tests/test_rays.py` count the posings, face tests and measures per frame. The stage durations `pipeline` prints use `time.monotonic()`, which does not count a laptop's sleep as the wall clock does.
- **Known:** the stretch bound 2.5 is the build's; a random pose within the limits can pass it.
- **Open:** props beyond boxes, cylinders, rings and a band (§40); files for a new setup. `hop` or `lift` with holds stay refused (§10).

## 16. The shin's rotation

`shin.rotation` turns the shin about its own bone, on the existing joint (the lighter model's 76 joints are spent). Range `limit` −30 to 40, `easy` −25 to 30 (a knee at 90° turns 20–30° in, 30–40° out, and turns in by itself as it bends further). A straight knee is locked, but the range stays one per rotation, as the contract couples no ranges (combined limits, §22); a pose keeps it near 0 with the knee straight, and `reach` scales it by the knee's flexion up to 90°. The skin is unchanged: the knee stays a hinge for the hand-over (`Skeleton.hinges`). Rejected: `twist` along the shin (meant for a bone turning beside its parent's; it would hand the calf to the thigh). Known limits: the patella is fixed to the shin and turns with it, 12–23 mm sideways; the range sweeps turn it only with the knee straight.

## 17. A stance that holds

- **`reach`:** limbs on a pose or key, legs by `thigh`, arms by `upper_arm` (§27). Motion files only; the metadata's rotations already hold the bent limbs.
- **Solve:** after the placement, thigh, shin and foot take the angles nearest the frame's own at which heel and ball meet their targets with the sole flat. Each step meets the targets to first order by least squares and goes the rest of the way towards the frame's angles, so its fixed point is the nearest solution, whatever the path, and a port arrives at the same angles (the runtime within 0.01°). Rejected: damped least squares (the feet miss by what it damps), Gauss-Newton from the frame's angles (path-dependent). The knee may not straighten past 0 or past the frame's own flexion if less. Safeguarded steps: §27.
- **In a clip,** heel and ball of a reaching leg are pinned where they are when each hold begins (a squat of two poses dragged its feet otherwise); a pose by itself keeps them free along the plane.
- **"Stance"** (§4.6, `verify.stance`): `inside` 100 mm comes from the squat to mirror (80 mm), above the example's 70.
- **Feet that bear weight:** the knee rule was made for the squat, where feet that carry the body with the knees fallen in look unstable. So the knee is judged only where the feet bear weight: not where the figure rests on the floor alone and its centre of mass (§20) lies the balance's 10 mm inside the support of the other places held on the floor, their skin within 1 cm of it. Seated on the floor leaning back on the hands with both knees let fall to one side (131.3 mm inside one foot) looks right while the seat and the hands carry the body. The places held count, not every point that touches: the glute bridge's arms lie on the floor beside it, and by statics alone they and the upper back would carry it. Heel, ball and roll stay judged for every foot held flat, the slide of unheld feet for every pose; a figure held by a prop has its knees judged. Fixture: `tests/data/seated_knees_aside.yaml` passes; the squats the owner rejected (§12) keep failing.
- **The squat** (`rig/motion/squat.yaml`): the arms in front, 5° below level from halfway, upper arms turned 30° in and forearms 30° less, so the palms stay down, because the shoulder folds by how the arm is turned, not only where it points. Chosen over the hands on the hips (they look worse). Its depth is the owner's (§14 "Decided"); deeper, the ankle reaches its 35°. Rejected: the lighter model's weights evened 16 rounds more over the trunk-to-limb hand-over (its surface stops following the full one).

## 18. Reference data for ports

`human-muscle-rig.ports.json` (`files.ports`), written by `pipeline/ports.py` from the pipeline's own values (a test rewrites it byte for byte), lets a port find which rule it got wrong. It holds the input as a motion file and, per case, every step's result (spelled angles, solved rotations, the turn, the placed pose; for clips the sampled frames, the timelines and the placed frames), each step fed by the file's value of the step before. It is self-contained: computed from its own `motion`, the examples it builds on resolved inside. How a port reads it: INTEGRATION "Testing a port". Left out: `hang`, and the lighter model (placement runs on the full one).

## 19. Colours that read clean

A patch shows the working muscle that lies under one that does not: painting the covering would claim it works, painting only the deep one shows nothing. A patch is a whole region with a smooth outline, as regions classified face by face came in pieces and, where two entries met, the first took the face (the patchiness the owner saw).

- **"Colours read clean"** (`verify.check_clean`, `patches.Regions`). Limits: no island, at most 1 cm² sticking out; 4 cm² lies above every island measured, 1 cm² between clean (0.5) and jagged (1.6–2.4) regions.
- **Shared cells:** 378 (external oblique: iliopsoas with internal oblique and transversus), 380 (trapezius lower: rhomboids with erector spinae), 382 (trapezius upper: splenius with erector spinae). Retired 338 and 358; lighter-only 334, 348 and 354.
- A structure's own outline against its neighbours is anatomy and is not judged. The colour rule is the owner's (§14 "Decided").

## 20. Balance

- **Centre of mass** of segments (`pipeline/balance.py`, `rig/balance.yaml`): a port needs only the joints' rest positions. Chosen over filling the posed lighter surface (the full model's structures leave out the organs); the two agree within 11 mm on the horizontal when standing.
- **Support:** the convex hull on the floor of every skin point within 1 cm of it (§28).
- **Judged:** every pose and frame resting on the floor alone, holds on the floor or pins included, lying on the trunk too (§34); a figure held by a prop by §41's rule; not in the air or in a clip's flight (§37). A pose a clip of its file uses as a key, without a hold of its own, is judged in the clip, not alone. A clip's frame passes at rest, as it moves or as its momentum carries it (§41).
- **Margin** 10 mm (`balance.MARGIN`): between a user's two-pose squat (0.4 mm halfway) and `stand` held by heel and ball (11.5 mm), a third of the examples' least (22.9 mm, the deep lunge). It keeps a pose off the edge of its feet; it is not a promise of stability.
- **Deep lunge** stands on both feet: with the back toes flat the back knee stays about 20 cm up, and feet on both sides of the hips make the support a sliver, so they stand 3 cm inside the hips' lines.
- **Known limits:** men of mean build; the skin's support, not a shoe's; an unheld pose with a foot more than 1 cm up is judged on the other.

## 21. Posing in the viewer

The interface is viewer/DESIGN.md; the rules behind it:

- **Open** one motion file, public JSON only (YAML would need a parser), on top of the examples as shipped, spelled out by the ports' rules (§18), placed by `Holds.pose`, played by `playClip`. **`base`** builds on the examples as written, in both runtimes. **Save** downloads the file (a page cannot write back), every joint to 0.01°, with `setup`, `hold` and `reach`.
- **Holds** per anchor; **limbs that reach** are pinned where they stand when set (`Holds.pinned`), and each change places the root, then bends them (`Holds.keep`). A pin on a pose by itself holds nothing (§15).
- **Keys by origin** (owner): an example by its name, `file/<name>`, `library/<file>/<name>`, `making/<name>` (viewer/DESIGN.md, "Keys"); a bare name in a state copied from an older viewer still reads.
- **Keys on the stage** act only while it has focus (WCAG 2.1.4); lists are APG trees with the pose following focus, safe because a library pose is placed only after 150 ms of rest; zoom 0.25–12 m; a held key moves at its own rate; nothing glides. Interface changes leave the verification shots pixel-identical.
- **The debug state** carries holds, reach, the open file and the clip being made. A clip is set once and held at its end (`LoopOnce`).

## 22. The pose space

`pipeline space` (`pipeline/space.py`) measures where the surface fails over the rotations a user can set; it ordered §14 item 8 and found INTEGRATION's combined limits.

- **A share is one limb's:** whole-body shares add, so two arms and two legs at their worst corners fail a pose each passes alone.
- **The map:** the leg fails in 0 % of its box at `easy`, 1.2 % at `limit` (adductor brevis, §31); the arm in 2.3 % and 18.3 % of what a body reaches (coracobrachialis, the deltoids, §29, §35); the trunk's own surface holds; the lighter model's shoulder 2.8 % and 10.4 %. Measured with the limits before §36 and not run again.
- **Combined limits** (INTEGRATION's table): the blade's own upward turn plus the rhythm's within about 60° (under a hanging arm the rig keeps the arm's direction and slides it against the flank); flexion and abduction not both past 90° (they twist the arm; the general form is a bound on that twist); limbs in the trunk, which a body stops by contact. The shin's rotation with a straight knee passes.
- **Open:** fingers and thumb; whole poses of several limbs; a rule for what a body reaches.

## 23. The view an app gives

The owner's use: an app's user stops an exercise and spins the figure all round, with some zoom but not much.

- **Range:** the view's height at the orbit point from 0.9 m (half the figure) to 2.4 m, any azimuth, elevations −15° to +60°; as a distance `height / (2 tan(fov / 2))`, 0.78–2.08 m at RealityKit's 60°, where the closest views reach into the figure, so an app keeps its camera outside the posed bounds and above the floor (INTEGRATION "Camera").
- **`pipeline closeups`** (`pipeline/closeups.py`) renders that range by RealityKit, the app's renderer. Single dark pixels in its offscreen render come from the missing antialiasing.
- **The cut** (`patches._along`, with `seams` on the lighter model): a face across a cut edge is fanned from a new vertex (from a corner, a piece of no area reads as a turned face). The metadata's layer triangles count the cut model (the budget check reads them); a structure's `triangles` stays uncut.
- **"Outlines smooth"** (`verify.check_outlines`): the borders inside one structure, as paths split where three cells meet, sampled every millimetre; a sample strays by its distance from the path averaged with a Gaussian of 1 cm (`patches.STRAY`). A triangle's step strays by half its height, a spike by most of its length. Either model cut along its edges fails the limits (`colour.OUTLINE_LIMITS`).
- **Lines on the outside** (`shade.seen_lines`): the border lines are drawn only on the outside, as the border field reached a thin sheet's outer face from the muscle beneath and left grey blotches on the iliotibial tract. `tests/test_shade.py` limits the iliotibial tract's darkened faces to 6 % and the thoracolumbar fascia's to 5.5 % (its grey is the hollow's occlusion and stays). Rejected: the outside from the lattice alone (kept the blotches), the faces the see-through rays meet (it would put the motion code into the model's cache key).
- **What stays:** the lighter budget has room for one more clip only (§32); its borders between two structures follow its edges (not judged); the full model's lines follow vertices about 1 cm apart.

## 24. Files for an app bundle

- **Names:** every release file is `human-muscle-rig.` plus what it is, so a flat group in an app bundle holds them without meeting an app's own names; `clip` and `setup` in the name keep a clip called `lite` or `motion` apart (a test). The metadata gives every path; INTEGRATION "Versions" records the renames.
- **Notice:** `dist/human-muscle-rig.NOTICE.md` is NOTICE.md with every relative link (`LICENSE`, `LICENSES/CC-BY-4.0.txt`, `docs/sources.md`) turned into a link to the file on GitHub (`build.REPOSITORY`), since a copy beside the model has no repository to resolve them in; NOTICE.md itself stays as it is (a test).
- **Compact clip file** (`pipeline/compact.py`, `dataFile`; INTEGRATION "Compact clip files"): the clip as `BakedClip` JSON, quaternions to 5 decimals and translations to 0.1 mm, raw DEFLATE (`NSData.decompressed(using: .zlib)` reads it), about 5.0 kB per second, 1/11 of the USDZ. It decodes with the types an app has for motion files. Rejected: 4 decimals (0.0106°, past the test's 0.01°); 16-bit floats or integers without `w` (half the size, but a format of our own and errors of 2.5° and 0.6°).
- **Key of the skeleton** (`compatibility.skeletonSha256`, `metadata.skeleton_key`; INTEGRATION "Versions"): an app that bakes or keeps motion against one build of the model needs to tell whether another build still fits, and the file's hash moves with every example, limit and text. The key is the SHA-256 of the canonical JSON of the joints (name, path, parent, position, in order), the structure ids (sorted: an app's own data names muscles by them) and the anchors (a baked root translation puts the body on equipment by them), the definition an app already computes from a stored build's metadata. Limits and degrees of freedom stay out (a baked frame does not change with them; whether it still lies within them is the app's to judge), as do poses, clips, masses, palette, texts and the version. The definition agrees with an independent Swift implementation. `VERSION` does not move with the field: it moves at a release.
- **The lighter USDZ without the timeline** (`variants.lite.files.usdzNoClips`, `export_usd.write(..., animated=False)`): an app that plays its own motion (compact clip files, a motion file) does not need the examples' clips in the model it loads, and the full USDZ's and the lighter one's hashes move with every example. The file has no animation at all, so nothing of the examples can reach it; it keeps the skeleton's rest transforms, which RealityKit reads as the rest pose. A test writes it with other clips and gets the same bytes. Rejected: a rest-only animation kept for the sake of check 3 (the timeline check is about the file with the clips).
- **Build record** (`human-muscle-rig.build.json`, `files.build`, `build.write_record`; INTEGRATION "Versions"): an app that copies the release wants to know which commit it came from, whether the tree had changes, and when; a time or a commit in any other file would move its hash on every build and with it the sums that tell a changed model from an unchanged one. So it is a file of its own, written after the others and before the sums: name, version, commit, `modified` (`git status --porcelain` shows anything, untracked files included, as a consumer would read it), `builtAt` (UTC, to the second), and the hashes of the metadata and of the skeleton key, which let a consumer tell what was built without reading the metadata. Two builds of the same sources differ in this file and in no other (a test). Rejected: the time in the metadata or the notice (every hash moves), `SOURCE_DATE_EPOCH` (the time is the point).
- **Open:** the flat group in Xcode is untried in a project.

## 25. The crease of the hip

- **Cause:** a point the share t of a turn θ carries about the joint moves square to its distance r; where t grows along that motion the tissue is driven into itself, its volume going as 1 − θ r ∂t/∂s. The field hands pectineus from pelvis to thigh along that path, on the inside of the bend, so past about 80° it folds flat or inside out. In-between joints split θ but not the path (§9).
- **Fix:** pectineus takes half its hand-over by its distance from the hip (`binding.outward`, `skin.outward`): the thigh's share grows from 0 at its point nearest the joint to 1 at 0.9 of the way to its farthest, and the share is the mean of that and the field's; it is evened out with its neighbours. The hip bone holds the tissue on it (`binding.hold`), which takes it out of rectus femoris and the deep rotators.
- **Rejected:** the hip's in-between joints handed out after the evening out; pectineus by `along`; `joined` 0.08–0.14 (adductor brevis inside out); more rounds of evening out; a field that conducts more round the hip; pectineus by distance alone (its origin leaves the pubis; a ribbon in deep bends); by the place across the hip or the distance from the flexion axis, adductor brevis or longus, or rectus femoris by distance (the squat's crossings rose); the femur holding its tissue (more flips); the hip bone holding the origin while the rest turns (spikes along the pubis).
- **Open:** the fold of the surface in the crease (§31); adductor brevis at the far corner; a pectineus that keeps its shape, which needs a joint aiming from the pubis at the femur, and the lighter model's 76 joints are spent.

## 26. Clips made in the viewer

- **Rules** (interface in viewer/DESIGN.md): "New clip" or "Edit clip" in the Clips tab; keys are own poses at times to 0.01 s, marked `pass`, reordered or removed; a key's pose is made for the clip (`<clip>_1`, …, every joint to 0.01°) unless taken over unchanged from a key; holds (pins included) and `reach` sit on the keys, the poses carry none; a key's row shows its pose kept by the clip's holds at its time (`Holds.keep`); after every change the clip is played by `playClip`; "Save file" writes clip and poses into the open file or `<clip>.motion.json`; the debug state records `making`.
- **Letting go:** the chosen key has rows "Lets go" with a switch for each place it holds on something (viewer/DESIGN.md); what the format refuses (§33: the last key and a place not held; §37: a flight that comes down on pins alone or ends in no hold) is refused in the clip maker before the clip fails, the last two with the runtime's reason; letting go of all a key holds is allowed (§37). What a key holds is read from the clip as played, before its own letting go, and the own pose a key goes to holds all of it, so that putting it back keeps the key valid.
- A clip made in the viewer is judged as any file is (a half squat as a frame of two keys fails balance, §20).
- **Known limit:** where a leg reaches with its knee within about 0.1° of straight, the feet barely set its bend, and the runtime and the pipeline stop up to 0.019° apart on the shin (4 µm at the root); it is the reach solve's, in both.
- **Open:** `hop`, `lift` and `checkAt` are kept, not set; setups are not made in the viewer; a key's pose takes the clip's name.

## 27. Arms that reach

- **Steps** are halved where they turn too far or leave the targets further off (`pose.REACH_LONGEST`, `pose.REACH_HALVINGS`). The fixed point is unchanged. Unbounded steps through a near-singular derivative sent every angle to a bound. Rejected: capping the step alone (the direction is wrong too), damped least squares (§17).
- **Failing clearly:** a limb more than 5 mm off a target or 3° off the turn it keeps stops the pipeline with the limb, place and pose or frame; `Holds.pose` and `Holds.clip` throw the same; `Holds.reach` and `Holds.keep` (dragging) do not.
- **Arms:** `reach: [upper_arm]` bends upper arm, forearm, radius and hand (8 angles) to the hand's one held anchor (`flat_palm` or `palm`). The shoulder blade keeps the frame's turn (re-applying the rhythm would move the shoulder with the angles being solved); written back by `Rig.anglesOf`, the blade's own angle takes the difference.
- **What a hand keeps:** on a line its angle to the bar, free to roll; on a plane (a pose by itself) its tilt, free to turn about the normal; on a point or pinned its whole turn; on a ring nothing (§40). A palm is as flat as the pose lays it (a rule would need the palm's normal as anchor data). In a clip the anchor is pinned where its hold begins.
- **Placement:** holds of reaching limbs weigh 10⁻³ beside the others, so the root meets the others first (alike where all or none reach, so nothing placed before changes); where a limb still ends more than 0.1 mm off, root and limbs are solved together (a metre counting as a radian; the centre of the turn: §37). Rejected: placing the root again round after round (it stalled).
- **Speed** (runtime): the Jacobi decomposition skips columns near underflow, keeps its result for the halvings and runs on typed arrays, bit-identical.
- **Examples:** the public pose `pike` (`rig/motion/pike.yaml`, on the balls of the feet because with the heels down the ankle's 35° stops the descent) and the clip `pike_push_up` beside it (the lighter model's budget raised for it, §32). It starts on `pike` with the palms and the balls pinned where that pose puts them (§37). A test bakes and checks the file and holds the palms on their pins in every frame; the bottom as a pose by itself (`pike_push_up_bottom`, a hand on a plane keeps its tilt, not its whole turn) is a fixture in `tests/data/`.
- **Open:** the palm's normal as anchor data; an arm reaching a place on the body.

## 28. More anchors

- **Anchors** with a point on the skin, a region and `within` (`rig/anchors.yaml`): each point is the skin vertex furthest the way the part rests.
- **Crown and back of the upper arm:** `crown` (the top of the head on the midline, 4 cm: what a headstand rests on) and `upper_arm_back` (the triceps, 60 % of the way from shoulder to elbow, 10 cm, a twin for each side: what a knee is held on in a tripod, `knee: {anchor: upper_arm_back}`). Its skin lies 2.4 mm off the point with the elbow bent 90 (the triceps bulges), a test.
- **Fixture** `tests/data/headstand.yaml`: a headstand on the crown and both palms, and a tripod, the same arms with the knees on the upper arms, thighs folded 124 (easy 120, limit 150); every check of `pipeline motion` passes on both models. A knee's place is narrow (1 degree of the thigh's abduction moves it 8 mm), and the lighter model's contact is read from its vertices, 9 mm apart on the arm, so a fit within 1 mm on the full model can read 9 mm on the lighter (limit 5).
- **`facing`**, an anchor entry: the direction out of the body at rest, by which holds on the body are judged and an app can lay a part down.
- **Limb on limb:** `{anchor: <name>}` holds a point on another anchor of the same body (the same side when unnamed). It moves nothing, since the root cannot bring two places of one body together; the pose meets it by its angles. `anchor`, as YAML reads `on` as true. A limb crossing another unheld is not judged.
- **A file's own anchors** (`anchors` in the form of `rig/anchors.yaml`, the rig's names refused) are read by the pipeline, schema, runtime (`placesOf`, `Holds.define`), Swift types and the viewer's library.
- **Balance** on all that touches the floor (§20); refitted for it: `planche` (root 92°, the weight 2 cm inside the hands), `front_split`, `pancake` (held by `seat` and `heel`). `hang: []` stops a base's limbs hanging.
- **Open:** a flat palm on a parallette bar (a cylinder lets the hand roll); hands held on the body (met by angles only; not offered in the Joints tab).

## 29. The shoulder

- **Teres minor and major** wrap the head of the humerus, and the field hands them over along that path, which a turn of 150° drives into itself (§25). So both go by distance over the half nearest the joint, the far half staying on the blade (`binding.outward`, `span: [0.5, 0]`), left out of the evening out with their neighbours evened without them (`evened: false`): teres minor keeps 0.88 of its volume at flexion 150 turned 60° out, where it kept 0.17. Rejected: by distance and evened (no change); neighbours evened towards it (the squat's crossings rose); the whole muscle by distance (the origin leaves the blade); bones holding the attachments (inside out); half by distance; the deltoid, clavicular pectoralis or coracobrachialis by distance (bone comes through, the crossings rise, or the muscle leaves the coracoid).
- **Abduction ends at 170:** the rest pose holds the arm 10.7° out, so 180 put the upper arm 51 mm in the head. "Limits hold" also fails a limb's own rotations at their ends where the upper arm or thigh lies more than 20 mm in the trunk.
- **Extension** reaches −130 (§38; `easy` −40) for the back lever and the hangs behind the body; the blade turns down as the arm goes back. A body also tips it forward, which the rig cannot (it would turn about a line through the blade; the joints are spent).
- **No switch for weight-bearing arms:** a body turns the blade up with a raised arm loaded or not; weight changes how high and how far round it sits (`scapula.elevation`, `protraction`). A switch would change what the arm's angles mean from pose to pose in both runtimes and the Swift types.
- **Open:** coracobrachialis and the deltoid at the far corners (a joint aiming from origin to insertion would keep them, a budget for the owner); the blade tipping forward; the lighter model's shoulder.

## 30. Hands on a bar

- **Anchors**, each the middle of a bar of 14 mm radius as `palm` is, held on a bar's axis: `palm_heel`, the bar under the heel of the palm, a hand on top of a bar (the support of a muscle-up, dips); `false_grip`, the bar in the crease of the wrist flexed 55° (less opens the crease, more closes it on the bar).
- **On the bar** they turn by §27's rule; a clip changing from one to the other jumps by their 18 mm, so the muscle-up keeps `false_grip` through its support.
- **Fixture:** the muscle-up in `tests/data/muscle_up.yaml` (the chin-up is the example of a hand on a bar), its arms fitted so the hand keeps the hang's angle to the bar 1.5–2 mm off the body. On `palm` the pull kept the forearm supinated and put the hands in the chest.
- **The elbows above the bar** lie within the limits (§38, §39): with the palms 56 cm apart they reach the shoulders' height; with the palms 40 cm apart, as in the muscle-up fixture, the arm's reach, not the wrist's, stops them about 11 cm above it.
- **Grip check** ("grip on a bar", `pipeline/checks/holds.py`): "anchors and props" judges only the held point, which a hold on the bar's line keeps on the bar for any turn of the hand, so this one measures, for every pose and clip frame that holds a bar (a cylinder) by `palm`, `false_grip` or `palm_heel`, the angle between the bar and the line of the hand it lies along, and in a clip how far a hand held on the bar's line slides along it. Limits from the examples: 30° and 5 mm. The chin-up is 1.2° off and slides 2.7 mm at most, the muscle-up fixture 12.1°; 30° lies 17.9° above that, and the knuckles stand 24° off square to the forearm, so a straight wrist on a bar square to the forearm (a hold the hand makes) is inside it; 5 mm is the miss an anchor may have. Fixture `tests/data/bar_along_fingers.yaml` (the wrist bent 40° off the chin-up's) fails it.
- **Open:** the fingers keep `bar_grip`'s bend (the palm is one bone and cannot wrap the bar); another bar needs its own fit.

## 31. The knee's fold, the hip's crease and inward turn

- **Knee:** popliteus lies 2–12 cm below the knee, and the field hands it over round the knee's axis, so a bend past 90° crushes it (§25); the upper calf stayed partly on the thigh. **Full model:** popliteus, soleus and both heads of gastrocnemius are handed from thigh to shin by their place along the shin's bone (`binding.cut`, `skin.cut`): popliteus keeps 0.84 of its volume with both knees at 160°, where it kept 0.30. **Lighter model:** behind the knee the shin's share runs with the angle round the axis (`binding.fold`, `skin.folded`, `lite.py` only), which halves the flips with both knees at 145° (0.74 → 0.36 %). Rejected: by distance (popliteus left the tibia, the calf came in front of the shin; how far a structure strays from its bone is measured beside the checks); by angle on the full model (gastrocnemius through the femur); the bones holding their tissue; popliteus alone, or with soleus only (they cross).
- **Hip's crease with the thighs level:** a known limit (INTEGRATION). Rejected: iliacus and psoas or rectus femoris handed over at the hip's line; the angle round the flexion axis.
- **Inward turn:** `thigh.rotation` reaches −60 at `limit` for a back leg at 90/90 (`easy` −30); bent 150° and turned 60° in, tensor fasciae latae keeps 0.28 of its volume.
- **Adductor brevis** at the far corner (bent 150°, turned 60° out): a known limit; the adductors lie on each other and go over as one, and other hand-overs move the loss to its neighbours.
- **Open:** both hips past 125° with both knees past 140° and working arms; adductor brevis; tensor fasciae latae bent and turned in; an inward range that shrinks with the bend (a combined limit).

## 32. Compact animations

- **GLB** (`pipeline/reduce.py`): a joint's rotations and the root's translation keep only the frames that interpolation of the keys round them cannot give back (the frame farthest off becomes a key until none is beyond the bound; slerp, linear for translation). Bounds 0.002° and 0.01 mm. `verify.glb_clips` reads the clips back by the same interpolation, so every check judges what a player shows (INTEGRATION "Animation").
- **USDZ:** one sample of every joint at the frames where any needs a key; the clips' places on the timeline stay. Little else is lossless: 75 of the 76 joints move somewhere, and the translations are one array of all joints.
- **Room in the lighter model's budget** (D5), the pike push-up clip in: GLB 0.62 MB, meshopt GLB 31 kB, USDZ 270 kB left; the clip takes 65 kB, 26 kB and 225 kB of the three files, so one more of its size fits. The owner chose the larger budget for it over a looser bound (0.05° fitted it, the joints off by up to 1.7 mm) or files of its own (§24); the bounds above stay. glTF's cubic splines would shrink the GLB but not the USDZ.
- **The compressed GLBs' skinning:** glTF-Transform's `meshopt` at its default level stores the root's translation to 12 bits per component, which a root 1 to 2 m from its rest place rounds by up to 0.5 mm in each axis: a shift of the whole figure, no deformation. The owner kept the encoding and the check changed: it measures the rigid shift of the whole figure (limit 1 mm) apart from the deviation left once the shift is taken out (0.5 mm), §36. A root further than 2 m from the origin exceeds what 12 bits hold, and the check's failure says so. The way out for such a file is `--level medium`, which stores animations exactly but grows the lighter meshopt GLB from 619 to 825 kB, past its budget; it is not applied.

## 33. Clips that travel and loops that close

- **Letting go:** a key's `let_go` lets go of anchors held at the key from the key's own frame on; the rest stays held, and a later key's hold takes them again: on a prop or the floor where the pose puts them, or by a pin where they come down. The key's frame is placed without the anchors let go and judged by the hold before as well (`held_frames`), so a hand or foot is judged at its place in the key's frame and is free after it. Refused: letting go of an anchor the key does not hold, or at the last key. Letting go of all a key holds is a flight (§37).
- **Rejected, letting go on the frame after the key:** the hold before is judged in the frame that begins the next, so a foot was judged one frame into its lift (about 6 mm up in a quick lift); it also put times between the keys into `holds`.
- **Pins go on:** a key that takes its pose's hold keeps the pins of the hold before on the anchors that hold names on a prop or the floor; a hold written on the key ends them. Otherwise the pose's floor holds replace the pins and the shift the pins gave the body stays, so a loop does not close (a clip on hands and knees ended 139.8 mm from where it began). Four pins on hands and knees whose distances the poses change cannot all be met; with the arms reaching (`reach: [upper_arm]`) every anchor is.
- **Runtime:** `planClip` (`viewer/src/engine/keys.ts`) does the same, and the reference data for ports has a clip `let_go`: a plank whose right ball is let go, lifted, and taken again by the plank's hold, which keeps the pins of the others. The clip maker sets a key's `letGo` with the rows "Lets go" of the chosen key, and keeps it when it puts a pose back (viewer/DESIGN.md, §26).
- **Fixture:** `tests/data/plank_step_out.yaml`: in a plank the right foot is let go, lifted behind, set down 227 mm out to the side and taken there by the floor, then lifted and set back: every check of `pipeline motion` passes on both models, the palms and the left ball keep their places, the loop closes to 0.0 mm. Its lifted poses bend the ankle so that the foot comes down without sliding: the stance check judges an unheld foot that touches the floor. No example clip: the release has no room (§32), and the fixture shows the function.

## 34. Lying on the front or side

- **Rest:** a figure held by `body` alone on a level plane (`pose.lying`) lies down to rest by rolling (`pose.rest`). Each roll lowers the centre of mass, so it ends (2 to 8 rolls, about 20 ms a frame). The root keeps x and z of where the figure was set down.
- **From its own tilt, every frame,** never from the frame before: the turn is a function of the pose, so the same pose rests alike in every frame and a loop closes. For the horizontal place, rejected: rolling about the pivots (more slide of the contacts, and it needs state across frames in the clip's placement); fitting the contacts to the frame before or to the hold's first frame (a limb the pose slides along the floor drags the body with it).
- **Only `body` alone:** every other hold keeps its rule, so nothing that stands, sits, kneels or hangs moves; a figure held by `body` and another place keeps the lowest point and turns to meet the other.
- **Balance** judges lying figures on all that touches (§20). `supine_rest`, and with it `crunch_top` and the crunch, are held by `body`, as on the floor rule the crunch's centre of mass lay outside what touched at the top; the pelvis rocks back by up to 8.8° as the trunk curls.
- **Runtime:** the metadata lists `masses` (each segment's share, joint and offset, from `balance.describe`), so a port and `Holds` find the centre of mass of §20 without the table; without them `Holds` keeps the lowest point.
- **Fixture:** `tests/data/lying.yaml`, on the front and on the right side, and a clip lifting the top leg 30°: every check of `pipeline motion` passes on both models; the clip's first frame is the pose alone and its loop closes. No example of its own on the front or side: `supine_rest` and the crunch show the rule in the release.
- **Not added:** anchors on the chest or side: the roll needs none.
- **Open:** a figure that lies and holds another place as well; soft tissue (the rigid figure rests on three or more vertices; what lies beside them stays as far off the floor as its shape keeps it).

## 35. The shoulder's far corners

- **Where it fails** (`pipeline space`, the arm's random poses a body reaches: the blade's own upward turn with the rhythm's within 60°, flexion and abduction not both past 90°): the full model in 2.3 % at `easy` (coracobrachialis) and 18.3 % at `limit` (coracobrachialis, the anterior and posterior deltoid, a few of trapezius middle and clavicular pectoralis), all by volume; the lighter model in 2.8 % and 10.4 %, all flips round the shoulder, most with the blade's own upward turn at 55–60°. Most of the poses that fail at `easy` also put the arm in the trunk past its limit.
- **Cause:** within 5 cm of the joint the field leaves coracobrachialis 0.65–0.74 on the shoulder's in-between joints and 0.2–0.33 on the blade, so its origin follows the arm, and the evening out mixes the blade's turn with two thirds of the arm's; at the corners that blend folds it. The deltoid's parts are alike (0.3–0.4 on the blade near their origins).
- **Rejected, coracobrachialis by distance** (`binding.outward`: on the blade over the fifth of the way nearest the joint, on the arm beyond 0.8 of it): evened out with its neighbours it did not hold; left out of the evening out it held but opened the armpit (see-through with the arms out to the sides); three quarters of the way from the field's share, it ran from the coracoid down in a hook and up beside the neck with the arms overhead, showing between biceps and pectoralis; half the way it lies right and holds, but took the squat's crossings over the 2.0 % a clip then had (§36 raised it to 3.5 %).
- **Rejected, the stages after the evening out** (each vertex keeping its mean share of the arm's turn, carried by two neighbouring stages): coracobrachialis worse, though the flips round the joint fall.
- **Rejected, the deltoid** (anterior and posterior by distance, with coracobrachialis at three quarters): it left the corners to clavicular pectoralis and trapezius middle, but took the squat's crossings to 2.14–2.26 %, over a clip's 2.0 % then.
- **Known limits** (INTEGRATION): coracobrachialis and the deltoid at the far corners stay as they are. Handed over in stages, by the field or by distance, a muscle across the shoulder either folds at those corners or swings out in an arc; a joint aiming from origin to insertion (§29) would keep it straight. The squat's crossings, which bound every change there, are spread over many pairs (ribs through intercostals the largest).
- **Open:** the lighter model's shoulder (not started); contact in the measure of what a body reaches (§22).

## 36. Limits by what shows

A move that works and looks right must not come out invalid because a limit was set too tight, and a later run must tell that nothing broke (owner). So each limit lies between the worst case that looks right and the first that looks wrong, found by a ladder (the case's joints moved in steps through the limit), measured on both models and rendered whole and in the closest view an app gives (0.9 m, §23), from more than one side; a limit moves only on such a measurement and renders looked at (CLAUDE.md).

- **A frame of a clip is a pose:** one set of limits judges both. A frame is posed and skinned as a pose is, and rotations that change smoothly show nothing between frames that the frames do not (the stretch check measures jumps between frames).
- **What the shares count:** flipped and distorted triangles are mostly folds that no view shows, and the share does not tell right from wrong: hanging with hips and knees bent to the ends of their ranges (150, 160) looks right at 1.90 % flipped, both arms raised 170 to the side with the blades turned up 30 past their combined limit look wrong at 0.94 % (holes at the blades). What shows of a fold, a face seen from behind, is what see-through counts, and it fails the blades (0.185 %).
- **See-through counts the views an app gives:** the rays of 8 of the 14 directions, those from 15° below to 60° above the orbit point (§23: level, and 35° from above); from straight above, straight below and 35° below no app looks, and from below the rays met the underside of a body on the floor. Fewer rays count more for each, so a frame can read high from a few rays along faces' edges with no flaw to see.

| Limit | Value | Worst that looks right | First that looks wrong |
|---|---|---|---|
| flipped, full | 2.0 % | hanging, hips 150, knees 160: 1.90 % | none by its flips (the blades turned up 30, 0.94 %, fail see-through) |
| flipped, lighter | 2.4 % | hanging, hips 140, knees 150: 2.34 % | arms overhead, the blades turned up 60: 2.67 % |
| distorted, lighter | 4.1 % | hanging, hips 150, knees 160: 4.07 % | none by its distortion |
| distorted, full | 2 % | hanging, hips 150, knees 160: 1.68 % | |
| volume per structure | 0.3–2.6 | lateral deltoid 0.39: an arm out 80 and 45 behind, both forward 90, the chest turned 45 | at 101 out, 0.29: not plainly right (§35's corners); stays |
| facing points crossing | 3.5 % | hanging, hips 150, knees 160: 2.74 %, most ribs under the intercostals, which other muscles cover | none of the ladders reaches 3.5 % |
| see-through | 0.16 %, lighter 0.4 %, of the views an app gives | going over upside down: 0.157 % in one frame; seated, soles together: 0.096 % | the blades turned up 30: 0.185 %; seated folded: 0.187 % |
| three.js skinning, meshopt GLBs | the figure's rigid shift 1 mm, the deviation left 0.5 mm; the uncompressed files 0.5 mm | pike_push_up at 3.0 s: shift 0.628 mm (lighter 0.619), left at most 0.128 (0.123) | a shift of 1.2 mm, a pixel at the closest view; none met |
| stance: the knee beside its foot (100 mm in, 50 out) | feet that bear weight (§17) | seated, leaning back on the hands, the knees fallen to one side: not judged | the squat with the knees fallen together: 179 mm in, only the feet held: judged, fails |
| balance on a bar or ring (§41) | at most 75 mm off what holds it | a support on straight arms 75 mm off; a hang 100 mm off (a turn of 6° does not show) | a support 100 mm off, the body plainly behind the bar |
| RealityKit: a shot with a setup shows its props | 0.5 % of the picture (§40) | a hang on rings with straps of 3 m in a tall frame: 0.87 % | a shot whose props are not drawn adds 0 %; one ring of two about 0.43 % |

- **The compressed GLBs' skinning** (owner's decision): the meshopt encoding shifts the whole figure by up to 0.85 mm and deforms nothing (§32); renders of the worst frames from the uncompressed and the compressed file differ at edge pixels only (a pixel is 1.2 mm at the closest view). So the check measures the figure's shift, the mean deviation over a frame's vertices of all its layers together, against 1 mm (one shift for all layers, or a layer lying 1 mm off the others would pass as a shift), and the deviation left in each layer against 0.5 mm, each reference point moved by the shift before it is matched to the nearest skinned vertex (matched before the move, a neighbouring structure's vertex made the shift count as deformation). A root further than 2 m from the origin exceeds what 12 bits hold: the failure says so and names `--level medium` (§32). `tools/skin-deviation.mjs` holds the measure.
- **Unchanged by it:** limbs in the trunk (20 mm, 10 mm), the ends of the ranges ("limits hold"), anchors and props (5, 5, 8, 15, 1 mm), the grip (§30), the balance (10 mm), the lighter surface following (1 % over 10 mm), the stretch. Where a case failed one of them while looking right, its fit moved, not the limit (a seated pose whose lighter model's seat lay 7.9 mm above the floor, of 5). A seated pose whose centre of mass lies 3.1 to 3.8 mm outside what touches the floor cannot hold, and fails.
- **Known limits that stay** (INTEGRATION): the blades turned up past their combined limit (holes, crumpled; one, the arms 120 out and 45 back with the blades up 60, passes the surface's checks); hanging with hips 150 and knees 160 fails the lighter model's flips at 2.66 % though it looks right, where the arms overhead with the blades up 60 look wrong at 2.67 %; the lateral deltoid at 0.29 and 0.26 of its volume (§35, §38).
- **Passing:** the squat to thighs level as a clip (0.91 % flipped, 2.00 % crossing, lighter 1.22 %; its crease looks as the squat's).
- **A failure names** its value, the limit, the frame and the structure with the most of it (deformation, crossings, see-through).
- **The record** (`pipeline/record.py`): the examples' measured values, and a test that fails when one gets worse by more than `record.NOISE`. Two runs here give the same values; another machine's arithmetic may move every rest position by a float32 step, which moved the triangle shares by up to 2.5e-5 (one triangle of the lighter model), see-through by 1.5e-4 (rays along a face's edge) and distances by 0.001 mm, so a value may come out worse by about three times that.
- **Fixtures:** `tests/data/limits_look_right.yaml` (the knee raise, the hanging tuck, leaning back from the bar, the seated soles, the open arm) passes `pipeline motion`; `tests/data/limits_look_wrong.yaml` (the blades turned up) fails it by see-through.
- **The joint ranges** that motion files asked for were judged the same way: the shoulder's extension (§38), the wrist's (§39); the others fit inside the ranges as they are (§39).
- **Open:** the pose space's shares (§22, §35) were measured with the limits before and are not re-run; see-through on its 8 mm grid counts a few rays per direction and so moves between neighbouring frames (a finer grid or several offsets would steady it, at more time); flips that show only where a deep muscle is shown alone (isolate, x-ray) are not measured apart.

## 37. Clips that start pinned, let go cleanly and fly

- **Pins of the first key:** a key's own hold that pins and begins holding (the clip's first key, or the first after a flight) begins after its pose's own hold at the same time: the pose's hold places the frame, and the pins lie where it puts them (in `holds` two entries share the time). A key whose pose has no hold pins where the floor rule sets the figure down. The floor rule alone set the push-up pinned from its first key (`tests/data/push_up_pinned.yaml`) 822 mm off balance in its first frame; it stands 224 mm inside.
- **Holds that begin in the same frame** begin there in turn, each from where the one before puts the frame.
- **A limb let go**, or one whose reach a key ends: a leg or arm that still reaches but whose hand or foot a hold lets go of reaches in that frame as in the hold before; after it, each of its joints keeps the turn it had there on top of the frame's own rotation, let go by 1 − u, u = s² (3 − 2s) of the share of the time to the next key, so that by then it is the frame's own. Dropped in one frame, the bend jerked the arm (15.1° in a frame) and left the palm 147 mm off the pin it was judged on; `tests/data/pike_hand_lift.yaml` lets go of a hand bent 3.7° at most 0.3° a frame. The reference data for ports holds the clip `reach_ends`.
- **The root where anchors are let go, or taken again on pins:** the frame is placed where the hold before put it, and the root goes to where the frame's own targets put it by the same ease up to the next key, in the directions of translation those targets fix, as a frame's palms off their pins moved the root 47.8 mm sideways in one frame. The turn needs no ease: the placement keeps the frame before's turn where fewer anchors hold, so it does not jump. A hold taken on a target, not a pin, is met in its frame.
- **A hand or foot taken again** by a limb that reaches bends onto its target in the frame of the hold that takes it, from the root where the hold before puts the frame, before the pin is taken there; otherwise the pin lies where the key's pose put the hand, on the floor or not, and a pause creeps.
- **Flight:** letting go of all a key holds gives a hold that holds nothing (`{}`): its frame is the last on the ground, placed by the hold before, and the next hold begins as a clip's first, from where the figure took off. In between only gravity acts: the centre of mass (the table of §20) follows the throw a + (b − a) t/T + ½ g t (t − T), g = 9.81 m/s² down, from where it is in the takeoff frame (a) to where it is in the landing frame (b), in the keys' time T between them; the turn on the root goes from the one to the other at a steady rate (no torque; the change of the body's inertia left out); the root translation follows from the centre of mass and the frame's own pose. The fixture `tests/data/hop.yaml` rises 110 mm in 0.3 s and comes down where it left.
- **Times that do not fit a flight** are kept, and the throw fits them: it rises g T²/8 above the line between takeoff and landing (0.3 s: 110 mm) and leaves at the speed it needs, so the path bends at a key that stops at the takeoff; keys that rise into the takeoff soften it. A catch on a bar needs the centre of mass still rising, T < √(2Δh/g) (0.22 s for a rise of 23 cm), or the hands come down onto the bar; a closed hand passes through a bar from below, so the hands stay open until the catch.
- **The landing** moves the root, in the directions its targets leave free and once its limbs are bent, so that the centre of mass lies where it was at the takeoff: nothing pushes a body sideways in the air (keeping the takeoff's place, a landing with bent knees threw the centre of mass 623 mm forward in a flight of 0.3 s). A jump does not travel: that needs a speed at the takeoff or a place to land, which keys do not give.
- **What the checks judge in flight:** "anchors and props" no anchor, but the body against props and the floor in every frame; "stance" no foot, not even one within 1 cm of the floor; "balance" leaves the frames out ("in flight"); "grip on a bar" only hands held on one; the rest as in every frame. The takeoff frame is judged by its hold, the landing frame by its own.
- **Refused:** a clip that flies to its end, and a landing on pins alone (nothing places them).
- **A frame no key moves stays:** where the limbs that reach cannot meet their pins from where the placement puts the root, the root and the limbs are solved together (§27) about a point on the axis of the turn the holds leave free (`_free_axis`: every move that keeps the places on their targets and the kept directions turns the figure; the line through two hands pinned on a bar), which moves nothing the translation counts, so the figure keeps the frame before's turn about it; where none is free, or a translation is free too, about the root joint. Turned about the root joint, a figure hanging behind the body crept 91 mm off the bar in a held second; turned about the axis, its root moves under 10⁻⁹ mm (§41). Rejected: aiming the solve at the frame before's turn and root translation (it holds still, but resists the keys' own turn about the bar by about 45 %); leaving the translation free (a pike slid 150 mm sideways); a centre at the mean of the targets, or where they fix most (the same pike turned, slid and jumped).
- **The solver's own jumps** (§14 item 33): (a) where the frame's own arm is far from any that meets its hold, the solution nearest to it can switch (a fixture whose hands roll over the bar in the false grip turns upper arm and radius 85° and 89° in one frame); (b) where the limbs alone first miss by more than 0.1 mm, the joint solve (§27) finds another optimum than they did (7.9° of forearm in one frame in the ports' `held_on_a_bar`). Tried and dropped: solving each frame from the one before as well and keeping the nearer; easing from one solution to the other at most 5° a frame; aiming the joint solve at the angles the limbs reached alone. Each kept state from frame to frame and moved a jump or made one; the examples have none (at most 1.1° a frame beyond the frame's own, in `pike_push_up`).
- **Not built:** a forward throw from the takeoff's own speed (it lands where it falls, and the landing hold would jump); the anchor let go kept in the root's placement with a fading weight (a hand lifting away would drag the root after it).
- **Runtime and ports:** `Holds.clip` takes the keys' times and does the same; the reference data for ports has the clips `pinned_on_the_floor_rule`, `let_go_reaching`, `flight`, `reach_ends` and `held_on_a_bar`, and its `pinned` and `let_go` start where the plank's hold puts them.
- **Open:** the solver's own jumps; a jump that travels; a hand or foot taken again reaches its target in the key's frame, not on the way to it.

## 38. The shoulder behind the body

Motion files from outside the repo ask for the arms behind the body past 90° (a hang turned over from an inverted hang, the arms vertical behind the trunk) and the elbows above the bar. Each was stepped through (a ladder), measured on both models by the pose space's measures (§22) and rendered whole and at the closest view an app gives (0.9 m, §23) from behind, the side and the front.

- **The limit** of `upper_arm.flexion` is −130 (`easy` −40). There the hang behind the body and a turn into it from the back lever's line, the arms reaching the bar, pass every check of `pipeline motion` with room: see-through 0.090 % as a pose and at most 0.123 % in the turn's frames (limit 0.16 %), the lighter model 0.179 % (0.4 %), the posterior deltoid 0.35 (0.3); `tests/data/shoulder_behind.yaml`, whose test also holds the hang at the end of the range. At −140 a turn into it reaches 0.156 % in one frame, within the measure's noise (§36) of its limit; at −150 the crease at the back of each shoulder opens into holes.
- **What shows:** at 0.9 m the back of the shoulder creases where the posterior deltoid meets the trapezius, dark from 90 on and no worse up to 140; the front stretches smooth; the lighter model shows no crease. Standing with the arm alone at −130 nothing fails.
- **The blade:** the rhythm (§9) takes off twice how far the arm points behind the shoulders' plane, and past 90 a rising arm points less far behind, so the blade comes back up (0 at about 107, +23° at 130) where a body tips it forward and turns it further down. The surface holds all the same, so the rhythm stays: a change would change what an arm's angles mean in both runtimes and the ports.
- **Decomposing:** with flexion to −130 the arm's other three rotations reach one held level, 45° back and turned fully inward without `horizontal`, so the viewer's test of `Rig.decompose` takes one raised to 110°.
- **Over the range:** the range sweep to −130 has no jump in the stretch (none up to −160, where the shoulder's turn from rest nears half a turn). The arm's map at `limit` (§22) moves little.
- **The elbows above the bar** lie within the shoulder's limits; what stops them is the hand and the grip's width (§39). With the palms 56 cm apart, the trunk leaning 25° and the bar 2 mm before the chest 15 cm below the shoulders, a fit of the arm puts the elbows at the shoulders' height, 21 cm above the bar, and passes every check (the fixture). An elbow bent 145 to 155 leaves the hand 15 cm from the shoulder, so a bar at the ribs, 27 cm below the shoulders, takes an elbow of 100 to 117.
- **The arms over the head and behind**, with a wide grip, fail inside the limits, not past them. From a V overhead to behind the back the arm passes 107° from hanging and 25° behind the shoulders' plane (abduction about 100° with `horizontal` about −28°), where the lateral deltoid keeps 0.26 of its volume (§35's corner; see-through up to 0.23 %). Over the top instead every pose on the way passes, but a clip through them fails: at the top the shoulder's turn from rest nears half a turn, where the stretch's side (INTEGRATION, the stretch of a pose) has two answers, and teres major jumps 0.35 between two frames. Both are known limits.
- **Not changed:** the deltoid's binding (§35), the lighter model's shoulder, the rhythm.
- **Open:** the deltoid handed over by distance (§35) was rejected for the squat's crossings over a clip's 2.0 %, which §36 raised to 3.5 %, and has not been measured against it; the blade tipping forward behind the body.

## 39. The wrist bent back to 115, and three ranges that were not the range

Motion files from outside the repo asked for four ranges: the wrist bent back past −100, the hip extended past −65, the hip turned in past −60 and the wrist bent to the side past 40. Each case was first fitted within the limits; the one that did not fit was stepped past its limit (a ladder), measured on both models by the pose space's measures (§22) and the checks of the body against the floor, and rendered whole and at the closest view an app gives (0.9 m, §23) and closer.

- **The wrist bent back:** a lean on flat palms, the body level, the balls of the feet on a box 40 cm high and the shoulders 20 cm ahead of the wrists, presses the heels of the palms 29.3 mm into the floor at −100 (the limit where a place is held is 15 mm), and from −110 the palms lie flat. Up to −125 the crease at the back of the wrist deepens with nothing that looks wrong on either model, whole, at 0.9 m or at 0.3 m; the surface round the hand stays well within the limits round a joint (at −115 6.9 % flipped of 22 %), see-through under 0.01 %, and the forearm's stretch changes smoothly (flexor carpi ulnaris shortens near the axis, §11).
- **The limit** of `hand.flexion` is −115 (`easy` −60): the palm lies square to the forearm at −94, so −115 bends a real wrist about 110° back, where it stops; the look would allow −125. `tests/data/wrist_back.yaml`, whose test also holds the lean at the end of the range. The combined range sweeps of `pipeline/rays.py` bend the wrist to −115 as well.
- **The hip extended** past −65 is not needed. Held by the knee, a back leg lies lower at the hip the further it extends, its thigh in the floor. With the pelvis tipped forward 25.5 and the spine bent back 4.6 per joint, the trunk upright, the back leg lies flat at −53.9 (the knee bent 14, the foot pointed 50.5): a pelvis tipped forward takes the place of extension at the hip, as a body's does. Whether such a pose balances is the pose's, not the hip's range.
- **The hip turned in** past −60 is not needed. Seated with a back leg bent 63, 75 out and turned 45 in, the knee at 79, the leg lies on the floor; bent 72 and turned 60 in it lifts, the thigh's knee end 48 mm above the floor. Every check passes.
- **The wrist bent to the side** past 40 is not needed: what stops the elbows above a bar in a narrow grip is the arm's reach. With the palms 56 cm apart the elbows come 18.7 cm above the bar in the false grip and 20.5 cm (the shoulders' height) on the heel of the palm, `deviation` at 40, and both pass every check; with the palms 40 cm apart they stop 11.2 cm above it, and a deviation free to 80 brings them no higher than 13.7 cm, and only with the hand 14 mm off the bar.
- **Not changed:** the hip's ranges, `hand.deviation`, the skin.

## 40. Rings and a band

The owner asked for rings and a band, the band with caution, as it stretches. Other equipment is boxes and cylinders that stand still (§10).

### Rings

- **A setup says** what a ring is and where it hangs (`rig/motion/setups.yaml`).
- **A hold on a ring** is held by `palm` (a fist round the tube, as on a bar), `false_grip` or `palm_heel` (§30) of one hand, one hand per ring, at the middle of its tube opposite the strap. It is a `point` target: where the tube lies when the strap is taut, `swing` (metres along x and z) from straight below `at`, as far from `at` as the strap and the ring reach when the ring leans `tilt` degrees off its strap towards the back of the hand: `2 r cos t + √(L² − 4 r² sin² t)`. A strap is straight and cannot push, and a held ring bears weight, so it lies at its strap's length; a ring nearer its top (the strap slack) or further (stretched) cannot be written. Refused: a ring swung up to its top, `|tilt| ≥ 90`, a ring held by another anchor or by two hands.
- **Placement** is unchanged: the figure is placed on the point as on a bar's. An app that knows nothing of rings places the figure the same.
- **The ring turns with the hand:** its tube at the grip lies along the hand's line (the knuckles for `palm`, across the wrist for the other two, §30) made square to the line from the grip to `at`, it leans by `tilt` about its tube, and the strap runs from `at` to the ring's point opposite the grip, its width along the tube (`Prop.held`). Rejected: the tube rolling free in the fist so that the ring's plane holds the strap (a support then runs the forearm through the ring's top); the ring fixed in the hand with its strap where it falls (the strap's length then follows the hand's turn).
- **Drawn per frame from the hand:** the files hold each ring's node at `at` with the meshes `ring` and `strap` as it hangs; a runtime sets their transforms from the anchor's joint each frame (INTEGRATION "Equipment", Rings); metadata anchors `palm`, `false_grip` and `palm_heel` carry `along` and `back` for it, a ring's hold its `tilt`. No per-frame data in any file: clips need nothing new.
- **Clips:** a ring is held from the first key to the last by one hand: letting go or taking it would leave it to swing, which is not modelled (refused, naming the time). Within that the ring turns with the hand in every frame.
- **A ring that moves while it is held:** a key that holds a ring by the same hand at another `swing` or `tilt` than the key before moves it there between the two keys (`from` on the ring's entry, the time of the key before), swing and tilt by the keys' ease and the point `grip` of them, so the strap is taut in every frame and the ring moves on the sphere about its strap's top; the hand is held there by the placement and by an arm that reaches. It stops at every key, as the ease of a run of passed keys would need keys the metadata does not list. Rejected: easing the point itself on a straight line (the strap slack in the middle of a swing); a hold at every frame (a hold that begins re-pins, and the metadata would list one per frame).
- **A hand on a ring keeps nothing of its turn** where an arm reaches it: the ring turns with the hand. Keeping the whole turn, as a hand on a point does, asked the wrists to bend past their range when the rings moved apart, and the root and arms solved together turned the figure in single frames so that a looping clip did not close; the hands keep the angles of the keys, and the line through the two hands is a turn the holds leave free (§37).
- **Checks** ("anchors and props", "grip on a bar", both models): the body against each ring and strap where the hands put them (`sunk` 8 mm, `pressed` 15 mm, as for any prop; the tube's middle and the strap's edges inside the body as well, §42); the strap as drawn within `strap` 5 mm of its length (the miss an anchor may have); the hand's line at most 30° off square to the line to the strap's top (as on a bar: a tube across the fingers fails). Balance on rings: §41, each ring carrying at its strap's top.
- **The RealityKit check** wants a shot with a setup to cover half a percent of the picture more with its equipment than without: `ring_hang_q`, framed with the straps up to 3 m, gains 0.87 % from its rings and straps (the figure covers 6.5 %), one ring alone would add about half that, and a shot whose props are missing gains nothing.
- **Examples:** `ring_hang` (the chin-up hang's arms brought out to the rings) and `ring_support` (straight arms, palms in, the rings leaning 20° out so that they lie beside the forearms and the straps run up outside the arms), with shots `ring_hang_q`, `ring_support_q` and `lite_ring_support_q`. The reference data for ports holds `ring_support` and its rings drawn, and the clip `rings_move`.
- **Fixtures:** `tests/data/ring_dip.yaml`, a dip on the rings (the arms reaching the rings, the elbows to 85°, leaning 30° forward), and `tests/data/rings_apart.yaml`, the rings swung 12 cm further out each and back under the support in a looping clip, pass every check of `pipeline motion` on both models. `tests/data/rings_wrong.yaml` fails: standing with the rings 3 cm above the hands the straps would stretch 21.6 mm; 8 cm below they would push 58.4 mm; a ring held beside the body by a hand whose knuckles stand upright lies 75° across the fingers (grip, limit 30).
- **Not built:** a ring that swings or is let go, a ring held slack, feet in the rings, both hands on one ring, the forces on the straps.

### A band

- **A setup says** what a band is (`rig/motion/setups.yaml`). Refused at load: `longest` not above `length`, `at` off every box, cylinder and the floor, an anchor that is a region or a pair of twins, a hold on a band. A band on a ring is refused (`at` lies on a box, a cylinder or the floor): its end would move.
- **It holds nothing:** placement, balance and the holds are judged without it; a band-assisted pose is judged as the pose without the band. Its pull is not modelled: which share of the weight it takes is the app's to say.
- **Taut only:** a band whose ends lie nearer than its length at rest would sag, a curve that depends on what it lies on; it is refused, and drawn by no runtime. Stretched past `longest` it is refused too and not drawn. Ends that meet are slack.
- **Round:** a flat strip seen edge-on disappears and needs a twist rule; a tube band does not. Stretched it thins, radius times `√(length / its length now)`, as rubber keeps its volume.
- **Drawn per frame** from its two ends: its `at` and the anchor's point by forward kinematics; the files hold an empty node at `at`, so a runtime that does not know bands shows nothing and the figure is the same. A clip cannot change a band's ends: the band belongs to the setup.
- **Checked** ("bands", the build and `pipeline motion`, every pose and clip frame): slack, stretched past `longest`, the straight line more than 8 mm (the depth the body may sink into a prop) inside the body or inside a prop or under the floor. The body is the lighter model's closed surface, which stands for both (the full model is many open shells); the last 2 cm at the body's end are left out, as the end lies on the full model's skin and the lighter surface lies a few mm off it there; the first 2 cm at `at` likewise for the prop it is tied to. Rejected: the full model's surface by nearest distance (open shells give no inside), a band that bends round the body (a curve with contact, beyond the narrow case).
- **Example:** `band_hang`, the chin-up hang with the thighs level, turned to hang under the bar (§41), a band from the bar 8 cm right of its middle to the right instep (setup `pullup_bar_band`: 1 m at rest, 12 mm thick, at most 2.5 m), stretched to 1.25 m and 0.25 m clear of slack, its line clear of face and chest; shot `band_hang_q`; in the reference data for ports. **Fixture:** `tests/data/bands_wrong.yaml` fails by name: slack by 248 mm, 52 mm past its longest, through the body by 103 mm (from the bar's middle down through a hanging figure), through a post by 32 mm.
- **Not built:** slack bands, loops, a band round something on its way, both ends on the body, an end that slides, its pull in balance and placement, a band that changes within a clip.

## 41. Balance on equipment, at rest and moving

Figures held by a prop are judged as figures on the floor are, at rest and as they move: figures on a bar looked as if there were no gravity, in poses a body cannot hold (owner). The rules for apps are INTEGRATION's "The balance".

- **The rule** (`pipeline/balance.py`), from statics: what holds the figure answers gravity with forces at the places it holds and with no turn, since a closed hand rolls about its bar and a palm or sole lifts at its edge; so the weight's line passes through the support of the places seen from above. The places: the skin within 1 cm of the floor (§20) or of a box's face held (friction keeps what presses on it from sliding), the held anchor's point on a bar's axis, the top of a ring's strap (`at`: a strap pulls along itself). Hands round bars at different heights also hold a turn, as forces that cancel at different heights turn the body: anywhere where one hand is above the other (a flag on a pole), else along the upright plane through both. So two hands on a level bar or two rings carry the centre of mass in the upright plane through them, one hand on its plumb line. Not counted: how far friction holds (no coefficient, no number from outside), the small turn a fist holds on a bar, a hold pulling the body down, the sideways pull of a strap that leans (the examples' lean 1° or less).
- **The measure:** how far the centre of mass lies inside the support, negative outside (§20's distance to the nearest edge line), the way out named in the body's terms by the pelvis's axes ("in front", "towards the feet", …); a support without area, a bar's line or a hand's point, has no inside, and the measure is the distance off it. The check names the worst frame of each kind: `pose tuck_beside_bar: centre of mass 701.6 mm off what holds it (at most 75 off), towards the feet`.
- **Limits:** on surfaces alone at least 10 mm inside (`MARGIN`, §20); on a bar or ring at most 75 mm off (`HELD`), by a ladder (§36) of an L hang turned about the bar and a support on straight arms leaning further forward: the hang's turn does not show up to 100 mm off; the support looks right to 50 mm, its shoulders begin to lean behind the hands at 75 mm, and at 100 mm the body plainly hangs behind the bar. A hang 100 mm off looks right and fails, as it would swing back.
- **Moving:** the holds give the body its acceleration against gravity and the change of its angular momentum about the centre of mass, and the point where they have to push (INTEGRATION's formula) takes the centre of mass's place; on a bar it says that the angular momentum about the bar's axis changes by gravity's turn alone. Both come from second differences of where the segments are, averaged over two frames either side (a passed key's spline bends the path at once), each segment a thin rod of its table length, no number from outside; a clip that does not loop rests before its first frame and after its last. A chin-up hang turned about the bar by gravity alone lies up to 479 mm off at rest and within 6.9 mm as it moves.
- **At rest or moving,** whichever leaves the frame further inside: authored clips ease between keys and are not exact physics (judged as it moves alone, the squat put the point where the feet push 44.8 mm behind the heels where at rest every frame lies inside). So an ease never fails a frame that holds at rest, and a frame off balance at rest passes where its movement carries it, timed as gravity would (the chin-up hang swung through ±20° in 1.1 s passes, in 1.6 s it floats); a pause or a creep is judged at rest. Rejected: the movement alone; a false grip that holds any turn about the bar (it would pass any pause in it).
- **Carried by its momentum** (`balance.carried`): an ease gets the speed about right where it gets the acceleration wrong, so a throw onto the hands passed at no timing, at rest or as it moved. A third way counts a frame as one body turning about the support's nearest edge: its turn's energy lifts the centre of mass by k = L² / (2 I g), which takes it over an edge up to √((h + k)² − h²) beyond it at its height h, and the frame counts at its distance inside plus that (with just the energy to come over the edge it reads 0, a test). A pause, a creep and a slow pass have no momentum to count. `tests/data/thrown.yaml` passes; `tests/data/thrown_wrong.yaml` (the keys at half the speed; a stop of 0.4 s over the hands) fails by the balance alone.
- **A pull above, a push below** (`balance.pushes`): a hand closed round a bar and a place held on an upright face of a box more than 1 cm above or below it hold a turn one way, as the face pushes the place off along its normal and the hand pulls the other way; the support stretches without end along the normal where the place lies below the hand, against it where above. A face only pushes, so the other way, two faces or two places on the floor hold no turn. `tests/data/pull_and_push.yaml` passes; `tests/data/pull_and_push_wrong.yaml` (the palm above the hand; the palm on nothing) fails by the balance alone.
- **What lies on a box:** only the points of the place held within 1 cm of the face held and over it carry: what lies beyond its edges with nothing under it carries nothing. The 1 cm of the floor stays (on the back on a box with a leg beyond its end, `tests/data/beyond_the_end.yaml`, the skin within 1 cm reads 76.2 mm inside, within 5 mm 22.5 mm off); with the hips beyond the end (`tests/data/beyond_the_end_wrong.yaml`) it fails by the balance alone.
- **Placed by gravity** (`plumb`, `pose.plumb`): a pose or a clip's key with `plumb: true` is placed by its hold and its limbs bent, then turned as a whole about the one axis its holds leave free (`_free_axis`, §37: two hands on a bar or two rings, a slide along it allowed) until its centre of mass lies in the upright plane through it, under the axis or over it as placed. The turn moves no held place off its target and turns no direction a limb keeps, so the angle comes in closed form: no second solve, no search. Refused by name: no hold, no free turn, more than one, an upright axis, a slide across the axis, `plumb` with `pass`, and a frame that has to turn with no axis (in the air, a hand let go). In a clip the frames between two keys that stop ease from the one's angle to the other's (u = s² (3 − 2s)), a key without it having none; the clip is placed as without the option and turned after, so a file without `plumb` bakes byte for byte the same. `ring_hang` and `ring_support` placed by gravity pass every check.
- **Fixtures:** `tests/data/plumb.yaml` passes every check on both models and fails by the balance alone without `plumb`. `tests/data/held.yaml` passes (the level hang with the arms 46° behind the trunk, the support with the weight over the bar, the swing in 1.1 s); `tests/data/held_wrong.yaml` fails by the balance alone (the arms square, the tuck beside the bar, the shoulders behind the bar, the swing in 1.6 s). `tests/data/shoulder_behind.yaml`'s clip into the hang behind the body holds its last pose a second, the reach solver turning the figure about the bar (§37); a test holds root and centre of mass within a micrometre over it. `band_hang` hangs turned 8.3° about the bar, its thighs bent so the legs stay level.
- **Cost:** each frame takes the centre of mass and 46 points, and skins near the floor only where the joints' reach leaves part of the body within 1 cm of it: a frame held by a bar alone skins nothing.
- **Runtime and ports:** `Holds.pose` and `Holds.clip` do the same, at most 0.0003° and 0.004 mm from the pipeline; the reference data for ports has `hang_legs_forward`, `support_upright` and the clip `plumb_on_a_bar`. "Open file" in the viewer places and plays a file's `plumb`; the Joints tab and the clip maker do not set it.
- **Open:** friction's limit and a grip's own turn (a figure on a bar may lie 75 mm off); a body held by `body` on a box rests on its lowest point wherever it lies (the placement takes a face's plane alone), so with a leg beyond the end it rests on that leg, and `back` holds it there; the distance off a long thin support reads its nearest edge line, less than its distance beyond the support's corner; `carried` takes the body's shape as fixed in the frame.

## 42. The body against equipment, measured through the body

From the body's side alone, a vertex inside a bar of 14 mm radius reads at most 14 mm, and only one that happens to lie on the axis reads that much. A held place may press in 15 mm, more than a bar's radius, so no bar through a held hand, wrist or thigh could fail, and a prop thinner than 16 mm could fail nowhere.

- **From the prop's side as well:** a prop says where its solid lies as lines with the solid round them (`Prop.cores`): a cylinder its axis and radius, a ring the middle of its tube with the tube's radius and its strap's edges, a box its twelve edges. Where such a line lies inside the body's closed surface, the lighter model's, which stands for both models as it does for a band (§40), the prop lies in the body by the line's radius and the distance from the line to that surface: how far the prop would have to move to leave the body. A box's faces stay the vertices' to judge, as a box is thicker than their gaps; its edges catch a corner pressed into a limb between them.
- **One measure:** the deeper of the two is `sunk`, or `pressed` where the surface nearest the line belongs to a place held on that prop, in every pose and clip frame, a flight's too (§37); the limits are 8 mm and 15 mm. A failure names the prop and the joint that skin is bound to: `pose thigh_through_bar: bar into thigh_r by 56.2 mm (limit 8)`. The record's `sunk` and `pressed` are the same measure.
- **Rejected:** points on the prop's surface (thousands a bar and frame, tens of thousands a box); the full model's own surfaces (open shells have no inside, §40); the distance to the nearest vertex, which the band check takes (up to 5 mm long on the lighter model's 10 mm edges, where a held hand has 1 mm between a bar's radius and its 15); and leaving held places to the vertices, which a thumb through the bar a hand holds passes.
- **What it holds:** a thumb across the bar the hand holds. `tests/data/shoulder_behind.yaml` takes the thumb 5° further out of the palm for it; `tests/data/bar_along_fingers.yaml` runs the bar through the thumb by 21.6 mm (11.8 by the vertices) and fails "anchors and props" as well as the grip.
- **Fixtures:** `tests/data/through_the_body.yaml` fails by "anchors and props" alone, on both models: standing with the arms level in front, a bar 12 mm thick through the middle of both forearms and the same bar from front to back through the middle of a thigh, and the chin-up hang with the thumb drawn 15° into the palm, through the bar the hand holds. `tests/data/against_the_body.yaml` passes every check: the forearms on the thin bar, its axis outside, the thigh against it, and the chin-up hang.
- **Cost:** a frame poses the lighter surface only where a prop comes within 5 cm of the shown body's box, and tests the lines against the faces whose boxes meet them: about 7 ms a frame for each model.
- **Open:** a box thinner than 16 mm, whose faces a limb could cross between its edges and between the vertices (none in a setup); a prop's line through a crease that the lighter surface closes and the full model leaves open (§13.4: crevices under 7 mm close) reads the crease as body.
