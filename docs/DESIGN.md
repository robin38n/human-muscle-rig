# human-muscle-rig — design

The full record, with every measurement and how each result was reached: `git show 20b21a4:docs/DESIGN.md`.

This file keeps the decisions (§2), the design as built (§4) and, per area (§8–32), the rules and numbers the code relies on, the known limits, and what was tried and rejected so that it is not tried again. The goal and the open work: §14. How to run: [README](../README.md). The contract: [INTEGRATION.md](INTEGRATION.md). The viewer: [viewer/DESIGN.md](../viewer/DESIGN.md). Changes: [CHANGELOG](../CHANGELOG.md). Licence evidence: [sources.md](sources.md). Nothing is published, and git is local only.

## 1. Proposal in brief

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
- 3.0 stays out for good (owner, 2026-11-15).

| Decision | Outcome |
|---|---|
| D2 name | `human-muscle-rig` |
| D3 copyright line | Robin Neubauer |
| D4 minimum iOS | iOS 18 for the integration notes; the assets need nothing newer than iOS 15 APIs |
| D5 lighter model (2026-11-19) | One simplified model for recent phones (A15-class GPUs and newer), no further variant: at most 45k triangles, one mesh, material and draw call, opaque, no x-ray, the same palette; GLB ≤ 2.6 MB, meshopt GLB ≤ 0.6 MB, USDZ ≤ 2.6 MB (GLB and USDZ raised from 2.5 by the owner on 2026-11-25 for §23's cut). The main training groups stay separate structures; deep muscles show as patches; the fingers stay, simplified. Built beside the full model (§13). |

## 3. What the research established

- The BodyParts3D licence page has said CC BY 4.0 since 2025-02-27; the mesh headers still carry the old ShareAlike text (sources.md). Z-Anatomy is CC BY-SA 4.0 with NonCommercial parts; no project looked at ships permissively licensed rigged muscles; MakeHuman is CC0 without muscles or skeleton.
- The 4.0 meshes are closed once duplicates are welded; the musculoskeletal subset has 3.05 M triangles, so heavy simplification is needed.
- RealityKit loads no glTF on iOS. A USDZ authored with `usd-core` passes `usdchecker --arkit` and plays in RealityKit with skeleton, skinning and animation: one animation per file, sliced from one timeline or posed by `jointTransforms`, played on the rig entity. Blender's exporters are not byte-stable.
- Design for at most 4 influences, 254 joints (Filament), about 100k triangles on a phone, and no vertex colours in RealityKit.

![Three renderers](img/three-renderers.jpg)
*The same shots from the reference renderer, the GLB in three.js and the USDZ in RealityKit.*

## 4. Design

### 4.1 Model

One skinned mesh in four layers on one skeleton, each layer one primitive and material: `muscles` (about 75 per side, the deep ones for training included), `bones` (with cartilage and discs), `connective` (tendons, the iliotibial band, linea alba, thoracolumbar fascia, main ligaments), `shell` (the head; on the lighter model also hands and feet).

- **Structures** are the units an app highlights, with stable IDs (`rectus_abdominis_l`), merged or split to match training vocabulary (deltoid, trapezius and pectoralis major keep three parts; erector spinae and the small muscles of hand and foot are merged; no face or eyes).
- **Palette:** 512 cells in a 2048×8 RGBA PNG. U selects the structure; V carries baked occlusion and border lines, so muscles read apart without runtime AO; alpha hides or ghosts. 4-px cells stay exact under bilinear filtering.
- **Modes:** normal; isolate (an alpha test hides all but the chosen structures); x-ray (the chosen solid, other soft tissue a veil over opaque bones).
- **Symmetry:** the left side mirrors the right: meshes, weights and IDs.

### 4.2 Rig and skinning

- **76 joints:** root, pelvis, 5 spine, 2 neck, head; per side collarbone, shoulder blade, upper arm, forearm, radius (for pronation), hand, three joints per finger and the thumb, thigh, shin, foot, toes, and eight in-between joints (two each at shoulder, hip and the forearm's turn, one each at elbow and knee). Centres and axes come from the bone meshes and are in the metadata, so apps pose in anatomical angles.
- **Bones** are rigid, one joint each; vertebrae and ribs follow a blend along the spine. **In-between joints** take a share of their joint's rotation so a large bend happens in stages; along the forearm the tissue is handed to them by its place, so it twists with the radius. The shoulder blade glides over the ribs about a joint inside the chest, and the collarbone follows (§9). These rules are applied when poses are baked and stated in the metadata for apps that pose by hand.
- **Soft tissue** weights come from one volumetric field diffused from the bones, restricted for some structures to the joints they attach to (`joints`) and evened out, so neighbours move together instead of interpenetrating. Exceptions in the catalog and `rig/joints.yaml`: `along` (by place along the structure, §12), `outward` (by distance from the joint, §25, §29), `cut` (by place along the bone, §31), `hold` (a bone keeps its tissue, §9, §25). Linear blend skinning with 4 influences.
- **Range of motion** lives apart from the rig in `rig/limits.yaml` (`easy` and `limit`) and is exported with the joints.
- **Rest pose:** BodyParts3D's anatomical position; Y up, +Z forward, metres. Every pose carries the root translation that sets it down.

### 4.3 Animation

Poses and clips are motion files (§15): joint angles, timed keys, easing, baked at 30 fps with the shoulder rhythm, hanging limbs (`hang`), the root placed on the floor or on its holds (§10, §12), and limbs that reach (§17, §27). No mocap: the common libraries are not redistributable (Mixamo) or non-commercial (AMASS). Examples are demonstrations and fixtures (§14); apps make their own (INTEGRATION "Your own poses and clips").

### 4.4 Deliverables

Release assets in one flat folder, each file prefixed `human-muscle-rig.` (§24), listed in README's `dist/` table and INTEGRATION "The files": the full and the lighter model (GLB, meshopt GLB, USDZ with all clips on one timeline), per clip a skeleton-only USDZ that plays on either model and a compact file, the setups' props (§10), the metadata with its schema, the examples as motion data (§15), the reference data for ports (`human-muscle-rig.ports.json`, §18), palette, NOTICE and checksums. SemVer on the contract: major for changed IDs, joint names, rest pose or palette layout; minor for additions; patch for mesh and weight fixes.

### 4.5 Pipeline

`uv run python -m pipeline <stage>`, headless. `fetch` downloads the sources by URL with SHA-256 into `.cache/` (never committed). `all` runs `geometry` (bones simplified, soft tissue partitioned on one voxel lattice and re-meshed, missing muscles generated), `build` (rig, weights, shading, the lighter model, patches, baked poses and clips, GLB, USD and metadata into `dist/`), `render` (shots; Blender only with `--blender`), `runtime` (three.js and RealityKit), `contact` (contact sheets) and `verify` (§4.6). Also `motion` (§15), `space` (§22), `closeups` (§23), `preview`. Pins: README "Run it", `pyproject.toml`, `package.json`, the lockfiles.

- A stage reuses its result in `build/` while its inputs and imported modules are unchanged; pieces run in worker processes; runs take turns through a lock in `.cache/`.
- **Time and what rebuilds** (2026-12-02, 8 cores, 4 workers): a run of `all --blender` with every result cached takes 5.6 minutes, 3.4 of them the checks of `verify`, 1 the viewer's three.js checks, 40 s the build's files. A key takes in every module its stage imports, directly or not: an edit to `pose.py`, `anchors.py` and the like makes the see-through rays (1774 measures, 280 core-seconds) and the stretch run again, and an edit to `cache.py`, `parallel.py` or `paths.py` rebuilds geometry and the full and the lighter model (3.5 core-minutes) with it. Of `rays.py` the lighter model's key takes `first_hits` alone. Work is done once where it repeats: frames that pose the body alike are measured once (`rays.measure_postings`, in the build and in `pipeline motion`), and the checks and the record of the examples (§36) share what they measure per frame (`checks.body.once`: deformation, crossing, limbs and follow). Left, by size: the three.js checks (58 s) run again on files that did not change; the build writes its files again (39 s, of it 9 s placing the examples' clips); the stretch's jump search poses a frame once for each path (20 s); the record measures stance, grip and balance again per example (20 s).
- Blender does mesh processing, reference renders and the import check, never export: our writers give byte-reproducible files and one skeleton definition.
- The archive serves about 45 kB/s and forbids heavy load, so builds cache locally; at publishing the source zip could be mirrored as a release asset (CC BY allows it).
- Latin and English names are curated and cross-checked against Wikidata by FMA ID; German is curated (Wikidata covers under half).
- The viewer is Svelte and three.js built by Vite into a static page (hosting waits, §14 item 15), with the reference runtime in `viewer/src/engine/`; pnpm runs the JavaScript side (§14 "Decided").

```
catalog/   structures, groups, patches, vocabulary mappings
rig/       joints, limits, anchors, balance, usage, shots; motion/: example poses, clips, setups
schema/    JSON Schemas of the metadata and the motion files
pipeline/  the stages, the checks, motion, space, closeups
tools/     RealityKit check (rkcheck), glTF validation, viewer scripts
viewer/    web viewer; reference runtime in src/engine/
tests/     pytest (reads build/ and dist/), fixtures in tests/data/
docs/      design, integration, sources
```

### 4.6 Verification

Standards: glTF validator, `usdchecker --arkit`, JSON Schema. Runtime truth: `tools/rkcheck` (joints, clip ranges, parts, the Swift recipes, offscreen renders) and the viewer in headless Chromium. Skinning: a numpy reference against UsdSkel, Blender's glTF import and three.js, to 0.5 mm. Contact sheets of every shot from Blender, three.js and RealityKit, looked at before the owner sees them. Two builds give identical hashes.

The checks (`pipeline/checks/`, a module per area, run by `verify.py`) judge every authored pose and clip frame, on both models where they apply:

| Check | Limit, full / lighter model | § |
|---|---|---|
| deformation | distorted: area beyond 0.35–2.8×. Poses and clip frames alike: 2 % distorted, 2 % flipped, volume per structure 0.3–2.6. Lighter: 4.1 %, 2.4 %; no volume | 9, 13.6, 36 |
| limits hold: each rotation at its ends | round the joint 20 % distorted, 22 % flipped / 36 %, 22 %; upper arm and thigh at most 20 mm in the trunk | 9, 16, 29 |
| structures stay apart (full) | facing points crossing by more than 2 mm: 3.5 % in a pose or clip frame | 9, 36 |
| limbs out of the trunk (full) | upper arm and thigh 20 mm, from elbow and knee down 10 mm | 10 |
| anchors and props | anchor 5 mm off its target, tissue 5 mm from the prop; the body 8 mm into a prop or floor, 15 mm where held; loops close to 1 mm | 10, 28 |
| grip on a bar | the bar 30° off the line of the hand it lies along (§30); a held hand sliding 5 mm along it | 30 |
| stance | heel and ball 5 mm off the floor and from where held; sole 3° off level; knee 100 mm inside, 50 mm outside the foot's line | 17 |
| balance | centre of mass at least 10 mm inside the support | 20 |
| see-through | 0.16 % / 0.4 % of rays from the views an app gives meet a face from behind first | 13.7, 36 |
| lighter follows full | at most 1 % of its vertices move more than 10 mm | 13.6 |
| closed 2-manifold (lighter); cells and patches seen | | 13.7 |
| highlights visible; roles visible | highlight on 0.2 % of the image; each role 2/3–1.5 of the share expected | 8, 11 |
| stretch | ratios 0.25–2.5, no jumps, mirrored to 1e-5 | 11 |
| colours read clean | no island; at most 1 cm² sticking out | 19 |
| outlines smooth | over 3 mm: 9 % / 7 % of the length; over 5 mm: 0.5 % / 0.6 % | 23 |
| budgets | §4.7, D5 | |

### 4.7 Budgets

Full model (`verify.BUDGET`): 180k triangles, 4 draw calls, 254 joints (76 used), 4 influences, GLB and USDZ 16 MB each. The first targets (120k triangles, GLB 8 MB, meshopt 3 MB, USDZ 12 MB) were given up with the owner's consent after the slice. Lighter model: D5.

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

## 7. Vertical slice (scope)

A trunk slice (pelvis, spine, rib cage, the trunk muscles with all six gap muscles, the clips crunch and side bend) went through every export and check before the full body, to prove route A. Outcome: §8.

## 8. Slice outcome (2026-11-12)

![The trunk slice in the web viewer](img/slice.jpg)

- **Geometry:** soft tissue is partitioned on one voxel lattice and re-meshed, not simplified mesh by mesh: neighbours tile without gaps, and generating a muscle is a voxel operation.
- **Weights:** the shared field alone tore the belly (six joints, four influences), so structures are limited to the joints they attach to, and surplus influences fold into neighbouring joints of the skeleton instead of being renormalised.
- **Shading:** the palette bakes occlusion and a darker line where two muscles meet (§23).
- **X-ray** draws highlighted structures solid in the viewer, the reference renders and RealityKit (there by a second instance), and "highlights visible" requires every highlighted shot to show its highlight in every renderer. Isolate in RealityKit needs a separate opacity mask; clips play on the rig entity (INTEGRATION).
- **Generated muscles:** internal oblique and transversus are layers of constant thickness under the external oblique; the latissimus ends below teres major, with a band to the humerus as its tendon. A structure may name a `surface` that lights up with it in the normal view (the erector spinae names the thoracolumbar fascia over it).
- Route A and the generated lats were accepted by the owner; the 120k triangle target is not binding.

## 9. Full-body outcome (2026-11-15)

- **Shoulder:** the blade turns about a point inside the chest, behind the part of it on the ribs (about its joint with the collarbone it swung 11 cm off the ribs). The collarbone has no rotations and follows the acromion. The rhythm takes off twice how far the arm points behind the shoulders' plane, so an arm raised behind the trunk turns the blade down.
- **`horizontal`:** the upper arm's outermost rotation, about the trunk's vertical, −45 to 90, so an arm held out and swung back is one angle (with `flexion` outermost it took three). Past 90 across the chest the arm comes round twisted, so that way is flexion's.
- **Weights:** tissue within 12 mm of the blade is fixed to it unless another bone is nearer; weights are evened out over all structures and bones together (one by one, neighbours sank into each other); limbs that merely touch exchange none except within `joined` of the shoulder (6 cm) and hip (10 cm); the humerus holds the tissue within 2 mm, fading to 6 mm (or its head came through the cuff); below the elbow the tissue is shared between ulna and radius by its place along the forearm (`twist: [0.1, 0.7]`; the nearer bone crushed the flexors). The left mirrors the right.
- **Poses:** `hang` lets a limb hang by gravity against the posed surface; `stand` has the palms to the body, and standing poses build on it.
- **Body:** hands and feet are the source's anatomy; the head is the rounded hull of the skin round skull and jaw, without the face, in the muscle grey. Closed gaps: larynx, trachea, pelvic floor, the patellar ligament (carved from rectus femoris), sheets thinner than a voxel, the iliotibial band laid against the skin.
- **Folds** (§14 item 8) are the flipped triangles, behind the knee (fixed, §31) and at the front of the armpit, more with the blade gliding overhead. A fold forms where tissue at distance r from the pivot turns by θ over a hand-over shorter than θ·r; in-between joints split θ but do not lengthen the hand-over. Arms overhead with the elbows bent pass as poses; a clip fails beyond 165° with the elbows past 120°. Tried without gain: more in-between joints at knee, shoulder or blade; sharper hand-overs; other `joined`; a smaller rhythm (the blade too stiff); helper joints pivoting at the crease (shorter r on one side, longer on the others); the swing and twist split of the humerus (a third fewer flips overhead, but the bone turns inside its tissue, and holding the tissue shears it: the candidate once that is solved); corrective shapes (they need targets solved with neighbours, a driver evaluated every frame and morph targets in both formats; Delta Mush per structure doubled the crossings).
- **Ribs under the shoulder blade** (known limit): ribs come through the intercostals by up to 12 mm, as these take 15–47 % of the blade's weights through the shared field. Rejected: intercostals rigid with the ribs, ribs holding their tissue, more evening out, `joints: [spine]`. Next to try: a region of the field of its own for the blade and its muscles, the blade conducting only into it, so the serratus slides over the intercostals.

## 10. Equipment and anchoring (2026-11-16)

- **Setups:** boxes, and cylinders along a model axis, in `rig/motion/`, in the figure's world (floor at y = 0), listed in the metadata and shipped as files of their own (§24). Baked into the figure, all clips' props would show at once, the RealityKit one-model check would fail and the picker would hit them.
- **Anchors** (`rig/anchors.yaml`): a point that moves with a joint (`palm`: the middle of a bar of 14 mm radius in the closed hand), a region of surface, or both, per side; more in §12, §28, §30.
- **Holds:** a pose or key's `hold` keeps an anchor on a cylinder's axis (sliding, or at a place), a box face or the floor (a point or region on its plane), or a `pin` where it was when the hold began, from its key to the next key that names one.
- **Placement:** the root translation is the least-squares fit of the held anchors to their targets (`pose.placement`); where a hold stays unmet the root turns too (§12); directions no hold fixes keep the previous frame's. Baked, so every runtime plays the same. Without holds, the lowest of every third vertex goes on the floor.
- **"Anchors and props"** reads the clips back from the GLB and holds from the metadata, so it judges what an app gets, at every vertex (`HOLD_LIMITS`, §4.6); a hand must lie within the prop's extent, and an ending hold must be met where the next begins.
- **Limits:** `hop` and `lift` do not combine with holds; clips do not travel (§14 item 24).
- **The chin-up** (`pullup_bar`: a bar 28 mm thick at 2.30 m):
  - the knuckle line lies 24° off square to the forearm, so the wrists bend to the thumb and the arms come in;
  - each finger bends at three joints of its own, about its row's line turned square to the bone it moves, so it bends in its own plane (bent as one row about the knuckle line they wound round the bar like a screw; owner, 2026-11-19); `fingers_01` to `_03` are chains that give a row one angle;
  - the thumb has `thumb_03`, hinges square to its bones, and `abduction` and `rotation` at its base, so its pad faces the bar;
  - elbow and knee hand their tissue to the in-between joints after the evening out (pronator teres 0.34 → 0.49 at 140°, at the price of a sharper crease); shoulder, hip and the forearm's twist do not, as they distort more that way;
  - "limbs out of the trunk" exists because the forearms lay 19.5 mm in the chest unseen by "structures stay apart", which follows only surfaces facing at rest: the rest body on a 4 mm lattice, each cell the trunk's or a limb's, each limb point's depth taken back to rest by the nearest trunk point's skinning; nothing within `joined` of shoulder and hip;
  - blade and arm slerped apart leave the keys' path (the hands slid 49 mm), so `chin_up` passes a key halfway (`pass: true`: keys between two stops share one ease on a Catmull-Rom curve of slerps). Rejected: interpolating arm with blade (it changes every clip), a stopping key (the hands halt);
  - a neutral grip passes the deformation check, but this bar would press 12 mm into it.
- **Open:** arms interpolated with their blades in every clip, the floor clips refitted.

## 11. Roles and stretch (2026-11-18)

Muscles and tendons in roles, several at once: `drives`, `assists`, `holds` (the steps the research found defensible) and `stretched`. Which muscles work is the app's input; how far a pose stretches each, the base computes. The rules for apps are in INTEGRATION "Roles: activated and stretched" and "The stretch of a pose".

- **Roles** are a convention, not data: the app paints the cell (and in the normal view the `surface`) in the role's colour; one role per structure, the first of drives, assists, holds, stretched. Colours (`viewer/src/engine/roles.ts`): a deep orange, an amber, a clear yellow, and blue for stretched, found by searching sRGB for the set whose closest pair lies furthest apart in OKLab for full colour vision and both red-green colour blindnesses; a test keeps them apart from each other, the highlight red and the grey.
- **Intensity** 0–1 runs in sRGB from a light colour to the role's own. The activation roles share one light colour (a pale lemon): they differ only in lightness for red-green colour blindness and the yellow lies by the bone colour, so no lighter colours of their own stay apart from bone and grey. So at one intensity a stronger role is darker, the roles meet at 0, and a weak driver can look like a strong assistant. A patch takes the strongest role of its structures, then its highest intensity (§13.2).
- **Attachments:** a structure's vertices within 3 mm of a bone (6 and 9 mm where 3 spans nothing), grouped by the bone's joint, at least 3 a group; the path runs from the two groups furthest apart in the skeleton through those between. A tendon on bone at one end runs on in the muscle that ends in it and reaches furthest; a muscle on one bone continues in a connective structure it touches (tensor fasciae latae through the iliotibial tract). A table in `pipeline/stretch.py` drops bones that nine structures only lie on (contact cannot tell lying from attaching where bones glide or crowd).
- **Wrap:** the rule is INTEGRATION's. Why it is continuous: the old rule switched from the short way to the long way at once (jumps of up to 56 %, a wrist flexor stretched only at the top of a push-up), while the way via the side alone holds a path to its side where nothing holds it. Rejected: the joint's rotation added to a rest angle (wrist flexors shorten with the wrist bent back); a blend reaching further behind; the segment's nearest point as the side (a hinge carries it off the arc). Straight lines without a wrap lengthened the triceps only 2–4 % at a bent elbow.
- **Threshold** `stretch.threshold` = 1.045: halfway between the most a neutral pose lengthens a structure (1.039, the supinator in `stand`) and the least a known stretch needs (1.049, the back leg's psoas in `deep_lunge`). `stretch.full` = 1.2. `viewer/src/engine/stretch.ts` is held to the pipeline's ratios; `tests/test_stretch.py` holds the stretches guides name in the example poses.
- **Known limits:** paths are lines, so a fan-shaped muscle is one line from the far end of its origin; a long structure stretches less as a whole than in its most stretched part (the erector spinae, sacrum to skull); rectus femoris stretches only with the knee bent; the source's biceps short head ends on the humerus, so the elbow does not stretch it; the rest pose's fully turned-out forearm makes turning it in lengthen the supinator; ratios compare a structure only with itself; a path ending near a joint's axis (flexor carpi radialis at the wrist) lands in the blend, and tendons held in a groove would need the way via the side, which the attachments cannot tell.

### What the example poses and clips use (2026-11-19)

`rig/usage.yaml`: example data from the literature with its sources and a confidence per entry, exported as `use` (`{role: {structure id: intensity}}`, one set per clip, one role per structure). Prime becomes `drives` (in a held pose, what carries the load), Syn `assists`, Stab `holds`. Measured intensity (%MVIC / 100) only where one study measured several muscles of the exercise on one scale (the chin-up); otherwise derived: drives 0.8, assists 0.5, holds 0.3, the middles of the conventional bands, scaled where a study bounds the exercise (plank and glute bridge under 45 % MVIC). EMG gives no order within a role, so the data does not say how hard an exercise is. Confidence is low for the jumping jack, the wall sit and the human flag. The table is the project's own compilation.

### Checks of the roles and the stretch (2026-11-24)

- **Roles visible:** in every render of a shot with `use` or `stretched` (three renderers, both models), the pixels nearest in hue to a role's colours at the shot's intensities over the pixels its geometry expects (rays one pixel apart, `role_paint`). Hue, as light darkens and highlights whiten without moving it; only saturation from 0.25 and value from 32; roles within 10° of hue count together; a role under 0.1 % of the picture is named, not judged.
- **Stretch:** the paths in every authored pose and clip frame and along the range sweeps (`rays.sweeps`, §13.1, 12 steps from rest). Bounds 0.25–2.5 catch a path looping round a joint or on a wrong bone. A jump is a change between neighbouring frames or steps that halving the step 16 times leaves at 0.005 or more. A pose and its mirror image agree to 1e-5; `rest` and `stand` stretch nothing.

## 12. Pivoting on hands and feet (2026-11-18)

- **Turn:** where §10's translation leaves a hold more than 1 µm off, the root's rotation is solved with it (Gauss-Newton on a small turn, the translation solved anew each step, to 1 µm or a step under 10⁻¹² rad); directions no hold fixes keep the previous frame's turn. Files a translation meets stay byte-identical.
- **Anchors:** `flat_palm`, `ball` (moves with the toes), `knee` (front of the patella, with the shin), `heel`, `toes`, and the regions `upper_back` and `back`, which rest with their furthest part. `knee` and `heel` carry `within` (5 and 4 cm): on a plane that much of the region round the point rests; on a point, line or pin the point is held. Regions take every vertex, as a sample does not mirror.
- **Pins between keys** over-determine the root and hold only while the pose keeps the distance from hands to feet; joints interpolated one by one drift, so such clips fit their keys together (and limbs reach, §17, §27).
- **Wrist axis:** a vector in `rig/joints.yaml`, square to the forearm and to the palm's normal. The axis across radius and ulna lay 20° off and rolled the palm. Rejected: keeping it as the coupling of extension with radial deviation (that coupling is a path through `deviation`; a fixed oblique axis rolls the palm). Extension to −100. The forearm keeps its carrying angle whatever its twist, so a flat palm under a straight arm sits about 3 cm outside the shoulder.
- **Contacts** (`poses_floor.yaml`, `poses_contacts.yaml`, setup `wall`): the angles with decimals are fitted so that every hold is met without a turn. A flat foot under an upright shin takes 1.5° of dorsiflexion; the knee's axis is not square to the thigh; toes tucked under a kneeling leg cannot lie flat, so the half kneel lays the foot pointed.
- **Tensor fasciae latae** is handed from pelvis to thigh along its length (`along: [0.2, 0.6]`), not evened out with its neighbours nor they with it; on the thigh alone its origin left the pelvis. Rejected: later hand-overs, the angle from the hip, evening with neighbours (it lost its volume). The look is accepted (§14 "Decided").
- **Handstand push-up:** known limits: elbows nearly straight back (a flat palm lets the forearm lean only towards the fingers), shoulders open to 161° at the top, no key halfway (a key stops the motion).
- **The squats the owner rejected** (2026-11-24): free feet turned out and slid; planted feet let the knees fall 18 cm inside, as the foot stands 25° outwards of the knee's hinge and the shin had no rotation (§16). The owner's reference: a real bodyweight squat, feet about shoulder width and a little out, knees over the feet, back straight and leaning, arms in front (§17).
- **Open:** elbows turned out over flat palms; a forearm that lines up with the arm when turned palm-down.

## 13. Lighter model and show-through patches (2026-11-19)

The owner's requirements: no surface that is never seen, but never a hole; a highlighted structure or one with a role shows its colour wherever it is seen, in untested poses too; "never seen" is judged over the range of motion.

### 13.1 Recipe: one closed surface instead of culled meshes and a core

The lighter model is the outer boundary of the body's solid, each face carrying the cell of the structure beneath, so whatever a pose opens shows the structure in front. Rejected: culling the full meshes to the faces seen, with a core behind (more triangles for the same look). The range of motion used for "seen": each rotation at both limits and halfway, and 46 combined sweeps (hip with spine and knee, shoulder with blade and elbow, forearm, wrist with fingers, ankle with toes, neck with spine, trunk twist and side bend; `rays.sweeps`).

### 13.2 Contract

INTEGRATION "The lighter model and patches" and the schema hold it: the `.lite.*` files beside the full ones, the per-clip, setup, palette and NOTICE files shared; `variants.lite` (one layer `body`, `modes: ["normal"]`, `doubleSided`); per structure `variants`; `patches[]` as `{cell, covering, deep, variants}`. Patch colour in the normal view: the highlight of the covering or a deep structure, else the strongest role among them at its highest intensity, else the covering's own paint; in isolate and x-ray a patch copies its covering. A patch cell lies in its covering layer's range, so an app that ignores `patches` looks as before but leaves patch spots grey when it highlights. The lighter model has the normal mode only (alpha would cut holes) and is double-sided, so a fold shows its colour, not a gap. Adding it was a minor version.

### 13.3 Catalog

- No keep, merge or drop decision: every structure keeps its cell wherever it reaches the surface.
- [`catalog/patches.yaml`](../catalog/patches.yaml) is append-only: entries `{deep, depth_mm, variants, covering: [{structure, cell}]}`, the left side at `cell + 1`, the first entry winning a face two reach, `joins` for shared cells (§19). Cells are written down, never computed, so a mesh fix cannot renumber them. Pairs found but not listed are named, not drawn (`patches.unlisted`, §14 "Decided").
- Depths: iliopsoas 90 mm (owner), piriformis and the hip rotators 60 mm (under the thick gluteus maximus), the rest 40 mm. The erector spinae entry comes last, as the rhomboids and splenius lie on it.
- Cells: the muscle range 334–383 is used up; free are 404–479 and 489–495. Retired, never reused: 338, 358 (§19), 398, 400 (below). `hand` 485 and `foot` 487 (`shell`, `variants: [lite]`).
- **No patches on the iliotibial tract** (2026-11-25): the deep muscles' roles showed as jagged islands in its white band (owner: "patchy highlighting"). The thoracolumbar fascia keeps its patch, since the erector spinae lights it by `surface` in the same role.
- Left out: subscapularis (it would show off its place), the deep forearm muscles (their groups light up anyway), coracobrachialis, scalenes, levator scapulae (on the surface), quadratus lumborum (under the erector spinae), popliteus.

### 13.4 Geometry of the lighter model

`pipeline/lite.py`, cached in `build/lite.pkl`. The owner's rule: everything at the level of the muscles, nothing over them, so hands, feet, head and fat add no volume.

- **Solid** on the geometry stage's 1.25 mm lattice; hands and feet closed as structures of their own. Fingers are round cones as wide as their bones plus 2 mm (owner: scrawny otherwise). The toes are hinted, one form per toe joined lower between them (owner: no toes looked like a shoe, the bare structures like a duck's foot); grooves narrower than the decimation keeps and toes drawn together were rejected. The front of the foot keeps the toes' weights as one. The head meets the neck flush. Crevices under 7 mm close (decimated, they fold into notches); cavities deeper than 25 mm that see little skin are filled; a 2.5 mm gap is carved where a limb touches the trunk or the other leg beyond `joined`.
- **Surface:** marching cubes of the smoothed distance field, mirrored, the largest piece; decimated by Blender with symmetry to 33,000 triangles and hands and feet to 5,000 of their own (in one pass the fingers gave theirs away); notches relaxed.
- **Cells:** each face takes the first structure along its inward normal (within 8 mm, else further), smoothed by a majority filter; a face no ray meets at rest (in the carved gaps) shows the nearest seen face's cell and keeps the weights beneath. Vertices on cell borders are duplicated, the left in mirror order.
- **Shade:** occlusion of the lighter solid; lines from its own cell borders (the lattice's mottled thin sheets). One primitive `Body`, opaque, double-sided.

### 13.5 Patches on both models

`pipeline/patches.py`; `patches.apply(model, variant)` cuts them into a model and returns the listed pairs, `patches.unlisted` names the rest. A covering face shows an entry where a ray along its smoothed inward normal meets a deep structure within `depth_mm` before any bone, averaged into whole regions (§19) and cut along the outline (§23). On the full model only faces within 2 mm of the free space round the body count, with cavities closed where skin interior more than 25 mm deep sees no skin. Rejected: depth alone (it closed the fat over the groin and lost the iliopsoas there) and a flood from outside (it counted the trunk wall's inner face). In the normal view the full model then shows what x-ray shows; on the lighter model every face counts. The iliotibial tract carries no patches (§13.3).

### 13.6 Skin weights

The full model's chain at the lighter vertices: the field sampled in the limb of the structure beneath, restricted to its joints, `along` where given, evened over the surface, hinges last; faces on bone rigid; mirrored, a midline vertex dropping a joint with its twin. The nearest full-model vertices' weights deform the same. Distortion is about twice the full model's and flips about the same, because one surface stretches over armpit and groin where the full model's muscles pass through each other. The owner set the limits from the first build with a quarter in hand (§4.6: `verify.LITE_LIMITS`, `LITE_JOINT_LIMITS`, `SEE_THROUGH`, `FOLLOW`); no volume per structure, and the sweeps' see-through is reported, not limited.

### 13.7 Exports, checks, viewer

- `build.models` makes both models and cuts the patches into a copy of the full one and into the lighter one. Placement, stretch paths and the holds fixture use the uncut model, whose border copies would join the floor sample and bone contacts. 16-bit indices for primitives under 65,536 vertices; the lighter material and USD prim double-sided.
- Every check runs on both models except "structures stay apart" and "limbs out of the trunk", which need separate structures; those, the deformation and "limits hold" judge the uncut full model. `viewer-skin-check.mjs --lite`; `rkcheck --lite` (check 12: a replaced material culls back faces unless `faceCulling` is none; masks take patch cells with their covering).
- `pipeline/rays.py`: parallel rays, the first face found by projection. Closed 2-manifold (lighter): no open or non-manifold edge, no turned face, one piece, outwards. See-through: rays on an 8 mm grid from 14 directions whose first face is met from behind. Cells and patches seen: every listed pair and lighter cell is met first from the front at rest, in a shot or in any pose, frame or sweep. Decided then: faces only in the carved gaps show the nearest seen cell; scapula, supraspinatus, subscapularis and gluteus minimus are `variants: [full]`.
- The viewer's Full/Lite switch, Lite in Solid only (viewer/DESIGN.md).

### 13.8 How it was built

In the full record.

### 13.9 Decided (2026-11-19)

The owner: one closed surface; double-sided, with limits of its own from the first build; the iliopsoas patch at 90 mm; superficial bone keeps its colour on the lighter model; the toes hinted (2026-11-24: "Lite looks good now"). As proposed: the first patch list, hands and feet as smooth forms with separate fingers, apps that highlight adopting the patch rule.

## 14. Goal and open work (2026-11-24)

The owner's goal: an open-source, fully riggable body model in two styles, the detailed and the lighter one, ready for an app or any other application to model movements and poses with. It does not come with every pose; a user defines poses by setting its parameters.

- **The parameters are the interface:** joint rotations within their limits, holds and equipment, and how they are set, stored, exchanged and checked, count for more than any pose in the files.
- **Examples are demonstrations and fixtures,** added where a function has none to show or test it; a catalogue of movements is not a goal.
- **What a user can set has to hold** over the ranges the limits allow. What a measurement over the range shows to fail broadly is fixed in its order or documented as a known limit (INTEGRATION "Known limits of a pose").
- **Both models stay in step,** with every function and check on either.
- **Open source:** a stranger can use the model from the release files and docs alone. The repository is public; a release waits for the owner.

### Open work, in order

Item numbers stay as first given. Done, and where: 1, 2, 5, 17, 20 §15; 3, 23 §21; 4 §18; 6 §22; 7 INTEGRATION "Known limits of a pose"; 9, 11, 18 §11; 10 the contact sheets; 12 §23; 13 viewer/DESIGN.md; 14 README; 19 §16, §17; 21 §20; 22 §27, §30; 24, 28 §33; 25 §34; 27 §31; 30 §30; 32 §37 and the clip maker's rows for letting go (§26).

| # | Work | Today | Size |
|---|---|---|---|
| | **Posing by parameters** | | |
| 26 | Rings and a band as props. | Props are boxes and cylinders (§10); rings are a torus and swing, a band stretches. | medium, if wanted |
| 33 | What §37 leaves open. | A limb whose reach a key ends with `reach: []` still drops its bend in one frame; a hand or foot taken again is pinned where the pose puts it, off the floor too (the check reports it); the reach solver has jumps of its own that no letting go causes (a forearm turning 8.4° in one frame). | small |
| | **The viewer** | | |
| 31 | The viewer's access, checked by hand. | Keys, help, announcements, forced colours, full screen, hints for the keyboard and assistive technology, the time field's refusals and About in full screen are in (§21, viewer/DESIGN.md). The reset button of a joint's slider has its target size, and `tools/viewer-access.mjs` runs the access check (viewer/DESIGN.md). Left: Safari's pinch, VoiceOver and the browser's own Esc in full screen are untried (how to check each: viewer/DESIGN.md). | small, by hand |
| | **The surface over the range** | | |
| 8 | Fixes in the order of the pose space (§22), what is left: adductor brevis bent 150° and turned 60° out (§31); the fold in the crease of the hip that stops the squat with the thighs level (§31); the lighter model's shoulder; the blade tipping forward (§29). Failing where limbs combine or in single cases: elbows past 120° with the arms overhead (§9), the armpit's folds, ribs under the shoulder blade (§9), pronator teres at a neutral grip with the elbow bent (§10), the gap between thumb and palm on a bar, toes tucked under a kneeling leg (§12), the kneecap shifting as the shin turns (§16), flexor carpi radialis with the wrist bent back (§11). | Fixed: pectineus in the hip's crease (§25), the two teres and abduction's end (§29), the knee's fold (§31). Tried and left as known limits: the crease with the thighs level, adductor brevis (§31); coracobrachialis and the deltoid at the far corners of the arm's box (§35: every attempt was taken back, it pushed the squat's crossings or the see-through over its limit or looked worse). The arm fails in 2.3 % of what a body reaches at `easy`, 18.3 % at `limit`. Cases where limbs combine, found in motion files outside the repo, judged again with the limits by what shows (§36, 2026-12-02): hanging with hips and knees bent 110°, hanging leant back 45° with the arms 135° overhead, tucks at hips 125–140° and knees 145–150°, and sitting with the soles together (hips 114°, 51° out, turned 53° out) pass every check now. Still failing, and known limits: the same seat folded further (hips 127°, 57° out: see-through 0.187 %, limit 0.16), and the lateral deltoid at 0.29 and 0.26 of its volume (limit 0.3) with the arm opened past 100° or over the head and behind. The pose space's map (§22, §35) was measured with the limits before §36 and is not run again. Ranges those files ask for beyond the limits: wrist extension past −100° (held palms 19.8 mm in the floor), hip extension past −65°, the hip's inward turn past −60°, shoulder extension past −90°. | hard, one at a time |
| | **Two models** | | |
| 29 | Clips in the lighter model's budget. | The pike push-up clip is held out of the release (§27): even with compact animations (§32) it is 17 kB (meshopt GLB) and about 100 kB (USDZ) over; at a bound of 0.05° it fits, joints off by up to 1.7 mm. The owner's decision: a coarser bound, a larger budget, or example clips only in their own files (§24). | small, once decided |
| | **Open source** | | |
| 15 | Release: hosted viewer (then phone viewports), package names (§1). | The repository is public (2026-11-28). File names for a flat app bundle are done (§24); the files as an Xcode folder reference are untried in a project; the release copy of NOTICE.md links into the repository by its address (§24). A hosted viewer and the first release wait for the owner. | |
| 16 | The Android recipe run once. | Written from the documentation (INTEGRATION). | small, optional |

### Not pursued

- More example poses, clips and props from a catalogue of movements: which movements an app shows is the app's.
- Data per exercise: `rig/usage.yaml` stays example data for the roles.
- `hop` and `lift` with holds (§10); clips that travel are in (§33, §37).

### Decided

- **Poses set by hand** are the model's use: what a measurement over the range shows to fail broadly is fixed in order or documented; single odd results of dragging get no effort (CLAUDE.md).
- **Limits** (owner, 2026-12-02): a move that works and looks right is not to fail on a limit set too tight, and a later run must be able to tell that nothing broke. A limit moves only on a measurement and renders looked at (§36); the examples' measured values are recorded, and a test fails when one gets worse. The see-through check judges from the directions an app's camera reaches, 15° below to 60° above the horizon (§36): accepted (owner, 2026-12-02).
- **Motion files** must be valid for Xcode and Swift (owner, 2026-11-24; §15).
- **The wrap** became continuous before any release fixed the ratios (§11).
- **Unlisted patch pairs** stay undrawn: each covers 20–75 faces, several pair structures that only lie near each other, and every patch adds cells to the contract; the check names them, so one can be listed when an app asks.
- **Tensor fasciae latae** in front of the hip is accepted (§12).
- **The reference runtime** stays in the viewer, not a package, until the release.
- **Publishing** (15): the repository is public since 2026-11-28, with its whole history; a release and a hosted viewer are the owner's word. On GitHub it has no wiki and no project board (owner, 2026-11-28: a wiki is "unnecessary maintenance work"); its social preview is `docs/img/social-preview.jpg`, the banner's figures at 2:1, set by hand in the settings.
- **Deep muscles in In use** keep showing through the muscles over them by patches, on both models (owner, 2026-11-25: "the current fix should stay"; §19).
- **The squat's depth:** 5 cm deeper at the owner's word, the hips 14 cm above the knees (§17); thighs level wait for 8.
- **The lighter model's budget:** GLB and USDZ 2.6 MB (owner, 2026-11-25; D5).
- **The package manager** (owner, 2026-11-27): pnpm stays ("keep pnpm since this change would not bring any benefits"); nothing needs a feature only pnpm has, and a stranger installs it by hand, as Node 25 and later ship no corepack.

## 15. Poses and clips as data (2026-11-24)

- **Format:** `poses`, `clips`, `setups` and optionally `anchors` (§28). JSON is the public form ([`schema/motion.schema.json`](../schema/motion.schema.json), INTEGRATION "Motion files"); the repo's YAML keeps the short, flat form, which reads well with comments and is what Copy angles writes. `pose.load` reads both, `pose.public_form` and `short_form` convert, and JSON must be in the public form, so that every JSON file the pipeline takes is one Swift reads. Rejected: the YAML in the public form; the short form in JSON. The command and the build check the schema (`strict=True`), `pose.Motion` does not.
- **Swift:** synthesized `Codable` needs fixed keys and one type per value, hence `angles` and `chains`, keys and targets as objects, `checkAt`, and `public` in the YAML only; unknown keys are ignored, so a new keyword is an optional property. `tools/rkcheck/Sources/Motion.swift` holds INTEGRATION's recipe line for line (a test); checks 13 and 14 decode the examples and the baked file against the metadata and the USDZ.
- **The examples** ship as `human-muscle-rig.motion.json` (`files.motion`), not in the metadata (another form for keys, templates loaded with the contract, two schemas), resolved: no `base`, every joint by name, 4 decimals, checked by `Motion.resolved`. `hang` is the pipeline's alone (it needs the body to rest against), so an example carries its result as angles; `pass` stays on the keys (`Motion.sample`, the runtime's `sample`).
- **`pipeline motion <file or folder> [--blender] [--out]`** reads the files on top of `rig/motion/`, bakes, checks and renders only what they define into `build/motion/<stem>/`, never `dist/`, with the release's checks and limits except "limits hold" and "cells and patches seen", which judge the model.
- **Judging a clip:** the work of `pipeline motion` is linear in the frames, 0.8 s of one core a frame whatever the clip (a case outside the repo of 631 frames with both hands on a bar throughout: 8 core-minutes, 0.6 GB; cut to 36, 66, 126, 246 frames: 37, 68, 109, 202 core-seconds; the whole file, 8 clips and 25 poses in 2568 frames: 1727 core-seconds, 12 minutes with other runs on the machine), three quarters of it the rays from outside and a tenth the stretch. The 2 h 06 min that case once took was not the clip: the laptop slept with its lid closed for 2 h 04 min of it (the power log), and its checks took 3 min in three other runs of the same code; a timer on the wall clock counts sleep, `time.monotonic()` does not, and the stage durations `pipeline` prints use it. The stretch poses a frame once for all its paths (before, once for each: two thirds of its time) and the rays measure frames that pose the body alike once (a hold: 108 of 636 frames), 605 to 486 core-seconds, every report, baked file and clip file byte for byte as before, no measure thinned out; `tests/test_stretch.py` and `tests/test_rays.py` count the posings and the ray measurements per frame. Open: `rays.first_hits`, 14 directions a frame over every face, is most of the rest; reordering its arrays to rows of corners measured 14 to 20 % of the rays and was dropped: `rays.py` is part of the lighter model's key, so every checkout would rebuild that model for it.
- **Known:** the stretch bound 2.5 is the build's; a random pose within the limits can pass it.
- **Open:** other props (§14 item 26), `hop` or `lift` with holds and travel (24), files for a new setup.

## 16. The shin's rotation (2026-11-24)

`shin.rotation` turns the shin about its own bone, on the existing joint (the lighter model's 76 joints are spent); positive turns the foot out on either side; the ankle stays put; the knee's in-between joint takes half. Range `limit` −30 to 40, `easy` −25 to 30 (a knee at 90° turns 20–30° in, 30–40° out, and turns in by itself as it bends further). A straight knee is locked, but the range stays one per rotation, as the contract couples no ranges (combined limits, §22); a pose keeps it near 0 with the knee straight, and `reach` scales it by the knee's flexion up to 90°. "Limits hold" poses its ends straight, at 90° and at 160° (`verify.BENT`). The skin is unchanged: the knee stays a hinge for the hand-over (`Skeleton.hinges`). Rejected: `twist` along the shin (meant for a bone turning beside its parent's; it would hand the calf to the thigh). Known limits: the patella is fixed to the shin and turns with it, 12–23 mm sideways; the range sweeps turn it only with the knee straight.

## 17. A stance that holds (2026-11-24)

- **`reach`:** limbs on a pose or key, legs by `thigh`, arms by `upper_arm` (§27), by the rule of `hold` (with the key, else the pose's, else the one before; `[]` ends it). A reaching leg's `heel` and `ball` need holds. Motion files only; the metadata's rotations already hold the bent limbs.
- **Solve:** after the placement, thigh, shin and foot take the angles nearest the frame's own at which heel and ball meet their targets with the sole flat. Each step meets the targets to first order by least squares and goes the rest of the way towards the frame's angles, so its fixed point is the nearest solution, whatever the path, and a port arrives at the same angles (the runtime within 0.01°). Rejected: damped least squares (the feet miss by what it damps), Gauss-Newton from the frame's angles (path-dependent). The knee may not straighten past 0 or past the frame's own flexion if less. Safeguarded steps: §27.
- **In a clip,** heel and ball of a reaching leg are pinned where they are when each hold begins (a squat of two poses dragged its feet otherwise); a pose by itself keeps them free along the plane.
- **"Stance"** (§4.6, `verify.stance`): `inside` 100 mm comes from the squat to mirror (80 mm), above the example's 70; an unheld foot keeps heel and ball within 5 mm of where it came down.
- **Feet that bear weight** (2026-12-02): the knee rule was made for the squat, where feet that carry the body with the knees fallen in look unstable, but it judged every foot held flat, also seated on the floor leaning back on the hands with both knees let fall to one side as a hip stretch (131.3 mm inside one foot, 105.0 mm outside the other), which looks right while the seat and the hands carry the body. The knee is judged now where the feet bear weight: not where the figure rests on the floor alone and its centre of mass (§20) lies the balance's 10 mm inside the support of the other places held on the floor, their skin within 1 cm of it. Heel, ball and roll stay judged for every foot held flat, the slide of unheld feet for every pose. Measured as the least share of the body's weight the feet must bear (a linear programme over the support): standing, squatting, lunging and stepping hold nothing but the feet, so they are judged as before; nearest on the judged side kneeling on one knee with the trunk bent to the side, 9.8 % (its centre of mass 62.7 mm outside the knee and back toes), `half_kneeling_stretch` 28.6 % (107.4 mm), the glute bridge 34.8 %, `deep_lunge` 55.5 %; the seated case 0 % (79.4 mm inside the seat and hands). The places held, not every point that touches: the bridge's arms lie on the floor beside it, and by statics alone they and the upper back would carry it (0 %). A figure held by a prop is judged as before. Fixture: `tests/data/seated_knees_aside.yaml` passes; the squats the owner rejected keep failing.
- **The squat** (`rig/motion/squat.yaml`): heels 280 mm apart, feet 30° out and flat; at the bottom the hips 140 mm above the knees, knees 70 mm inside the feet's lines; the arms in front, 5° below level from halfway, upper arms turned 30° in and forearms 30° less, so the palms stay down, because the shoulder folds by how the arm is turned, not only where it points. A key is passed halfway for the balance. Chosen over the hands on the hips (they look worse). Deeper fails at knee and hip (crossings past 2 %, the ankle at its 35°); thighs level wait for §14 item 8. Rejected: the lighter model's weights evened 16 rounds more over the trunk-to-limb hand-over (its surface stops following the full one).

## 18. Reference data for ports (2026-11-25)

`human-muscle-rig.ports.json` (`files.ports`), written by `pipeline/ports.py` from the pipeline's own values (a test rewrites it byte for byte), lets a port find which rule it got wrong. It holds the input as a motion file and, per case, every step's result (spelled angles, solved rotations, the turn, the placed pose; for clips the sampled frames, the timelines and the placed frames), each step fed by the file's value of the step before. It is self-contained: computed from its own `motion`, the examples it builds on resolved inside. Cases cover every rule (a test fails where one has none). Surface points are given as a rule on the GLB (the first `vertices` per layer, every `floorStep`-th for the floor, an anchor's region by weight and `within`), held bit for bit to the pipeline's choice. `port.test.ts` meets every case from the release alone; `Ports.swift` and check 15 decode it (INTEGRATION "Testing a port"). Left out: `hang`, and the lighter model (placement runs on the full one).

## 19. Colours that read clean (2026-11-25)

A patch shows the working muscle that lies under one that does not: painting the covering would claim it works, painting only the deep one shows nothing. The patchiness the owner saw was the patches' shape: classified face by face, the regions came in pieces, and where two entries met the first took the face.

- **"Colours read clean"** (`verify.check_clean`, `patches.Regions`): every authored pose and frame, in each colouring the viewer shows (In use, Stretched, both, the shots' highlights). A structure is its cell and patches on the outside; faces closer than 0.02 in OKLab across an edge make a region. An island is a region under 4 cm² bordering another colour of its structure; a face sticks out where its colour covers less than 0.35 of its structure around it (Gaussian of 1 cm). Only faces the frame's rays meet first count. Limits: no island, at most 1 cm² sticking out; 4 cm² lies above every island measured, 1 cm² between clean (0.5) and jagged (1.6–2.4) regions.
- **Regions:** an entry's region is where its reach, averaged with a Gaussian of 1 cm along the surface (`patches.SMOOTH`), is at least half; shared faces take the shared cell (`joins`), else the first entry's; then faces that stick out and spots under 4 cm² (`patches.MIN_AREA`) take the neighbouring cell, until nothing changes. Right side, mirrored.
- **Shared cells:** 378 (external oblique: iliopsoas with internal oblique and transversus), 380 (trapezius lower: rhomboids with erector spinae), 382 (trapezius upper: splenius with erector spinae). Retired 338 and 358; lighter-only 334 and 354.
- A structure's own outline against its neighbours is anatomy and is not judged. The colour rule is unchanged (§14 "Decided").

## 20. Balance (2026-11-25)

- **Centre of mass** of ten segments weighted by their masses (`pipeline/balance.py`), the table of de Leva 1996 (men) in `rig/balance.yaml` with its citation; each segment runs between two rest points and is carried by one joint, the trunk split in three. A port needs only the joints' rest positions. Chosen over filling the posed lighter surface (the full model's structures leave out the organs); the two agree within 11 mm on the horizontal when standing.
- **Support:** the convex hull on the floor of every skin point within 1 cm of it (§28; first the soles alone).
- **Judged:** every pose and frame resting on the floor alone, holds on the floor or pins included. Not judged: in the air, held by a prop, lying on the trunk (placement does not let a body roll, §14 item 25; judged since §34). A pose a clip of its file uses as a key, without a hold of its own, is judged in the clip, not alone. Statics only.
- **Margin** 10 mm (`balance.MARGIN`): between a user's two-pose squat (0.4 mm halfway) and `stand` held by heel and ball (11.5 mm), a third of the examples' least (22.9 mm, the deep lunge). It keeps a pose off the edge of its feet; it is not a promise of stability.
- **Deep lunge,** redone to stand on both feet: with the back toes flat the back knee stays about 20 cm up, and feet on both sides of the hips make the support a sliver, so they stand 3 cm inside the hips' lines.
- **Known limits:** men of mean build; the skin's support, not a shoe's; an unheld pose with a foot more than 1 cm up is judged on the other; a foot or body on a prop is not judged.

## 21. Posing in the viewer (2026-11-25)

The interface is viewer/DESIGN.md; the rules behind it:

- **Open** one motion file, public JSON only (YAML would need a parser), on top of the examples as shipped, spelled out by the ports' rules (§18), placed by `Holds.pose`, played by `playClip`. **`base`** builds on the examples as written, in both runtimes (`build/verify/written.json`; `tests/data/base-rule.*` holds both to the same angles). **Save** downloads the file (a page cannot write back), every joint to 0.01°, with `setup`, `hold` and `reach`.
- **Holds** per anchor; **limbs that reach** are pinned where they stand when set (`Holds.pinned`), and each change places the root, then bends them (`Holds.keep`). A pin on a pose by itself holds nothing (§15).
- **Keys by origin** (owner: "Structure better by origin folder"): an example by its name, `file/<name>`, `library/<file>/<name>`, `making/<name>` (viewer/DESIGN.md, "Keys"); a state copied before reads a bare name as before.
- **Keys on the stage** act only while it has focus (WCAG 2.1.4); lists are APG trees with the pose following focus, safe because a library pose is placed only after 150 ms of rest; zoom 0.25–12 m; a held key moves at its own rate; nothing glides. Interface changes leave the verification shots pixel-identical.
- **The debug state** carries holds, reach, the open file and the clip being made. A clip is set once and held at its end (`LoopOnce`).

## 22. The pose space (2026-11-25)

`pipeline space` (`pipeline/space.py`) measures where the surface fails over the rotations a user can set; it ordered §14 item 8 and found INTEGRATION's combined limits.

- **Method:** per limb (arm without the fingers, 11 rotations; leg, 8; trunk with neck, 9), left side, the rest of the body at rest; at `easy` and at `limit` each rotation at its ends, each pair at its corners, every corner of the box and 256 random poses, posed as a user's pose is; the release's measures with the limits for poses (volume, crossings and limbs on the full model only).
- **The map** (`build/space/map.md`, `map.json`, renders with `--blender`): per limb, level and measure the share of the random poses and corners that fail, and rows of rotations and pairs ordered by the share of the poses turned towards them that fail. Kept while models, limits and code are unchanged; not in `pipeline all`, no turn in the lock.
- **A share is one limb's:** whole-body shares add, so two arms and two legs at their worst corners fail a pose each passes alone.
- **Today:** the leg fails in 0 % of its box at `easy`, 1.2 % at `limit` (adductor brevis, §31); the arm in 2.3 % and 18.3 % of what a body reaches (coracobrachialis, the deltoids, §29); the trunk's own surface holds; the lighter model's shoulder 2.8 % and 10.4 %.
- **Combined limits** (INTEGRATION's table): the blade's own upward turn plus the rhythm's within about 60° (under a hanging arm the rig keeps the arm's direction and slides it against the flank); flexion and abduction not both past 90° (they twist the arm; the general form is a bound on that twist); limbs in the trunk, which a body stops by contact. The shin's rotation with a straight knee passes.
- **Open:** fingers and thumb; whole poses of several limbs; the stricter clip limits; a rule for what a body reaches.

## 23. The view an app gives (2026-11-25)

The owner: an app's user stops an exercise and spins the figure, "just 360 view and some zoom, but not too crazy".

- **Range:** the view's height at the orbit point from 0.9 m (half the figure) to 2.4 m, any azimuth, elevations −15° to +60°; as a distance `height / (2 tan(fov / 2))`, 0.78–2.08 m at RealityKit's 60°, where the closest views reach into the figure, so an app keeps its camera outside the posed bounds and above the floor (INTEGRATION "Camera").
- **`pipeline closeups`:** every public pose and each clip's keys, `checkAt` and deepest frame, from 8 azimuths at two elevations and two aims, in each colouring, rendered by RealityKit through `tools/rkcheck` on the release's USDZ (the app's renderer); sheets in `build/closeups/sheets/`; not in `pipeline all`, no turn in the lock. It found jagged patch outlines and grey blotches on the iliotibial tract (both fixed, below), the known folds, and single dark pixels of the offscreen render without antialiasing.
- **The cut** (`patches._along`, with `seams` on the lighter model): after the regions, each corner of a covering face takes the cell that covers most round it; a face with corners in two cells is cut where they cover alike; a face across a cut edge is fanned from a new vertex (from a corner, a piece of no area reads as a turned face); new vertices interpolate every per-vertex array; the left side mirrors; the clean-up runs again. The lighter surface stays closed by cutting each seam copy. The metadata's layer triangles count the cut model (the budget check reads them); a structure's `triangles` stays uncut.
- **"Outlines smooth"** (`verify.check_outlines`): the borders inside one structure, as paths split where three cells meet, sampled every millimetre; a sample strays by its distance from the path averaged with a Gaussian of 1 cm (`patches.STRAY`). A triangle's step strays by half its height, a spike by most of its length. Either model cut along its edges fails the limits (§4.6).
- **Lines on the outside** (`shade.seen_lines`): the border field reached a thin sheet's outer face from the muscle beneath. A line is kept in full only within 4 mm of another structure's outside (fading out by 7 mm), where a vertex counts as outside if no other structure's face lies in front within 6 mm or behind it within 2 cm and it sees out along a tenth of 24 rays. `tests/test_shade.py` limits the iliotibial tract's darkened faces to 6 % and the thoracolumbar fascia's to 5.5 % (its grey is the hollow's occlusion and stays). Rejected: the outside from the lattice alone (kept the blotches), the faces the see-through rays meet (it would put the motion code into the model's cache key).
- **What stays:** the lighter budget is nearly spent (§32); its borders between two structures follow its edges (not judged); the full model's lines follow vertices about 1 cm apart.

## 24. Files for an app bundle (2026-11-25)

- **Names:** every release file is `human-muscle-rig.` plus what it is (`.clip.<clip>.usdz`, `.clip.<clip>.json.deflate`, `.setup.<setup>.glb`, `.palette.png`, `.NOTICE.md`, `.SHA256SUMS`, …), so a flat group in an app bundle holds them without meeting an app's own names; `clip` and `setup` in the name keep a clip called `lite` or `motion` apart (a test). `dist/` is flat and emptied at each build. The metadata gives every path; INTEGRATION "Versions" records the renames.
- **Notice:** `dist/human-muscle-rig.NOTICE.md` is NOTICE.md with every relative link (`LICENSE`, `LICENSES/CC-BY-4.0.txt`, `docs/sources.md`) turned into a link to the file on GitHub (`build.REPOSITORY`), since a copy beside the model has no repository to resolve them in; NOTICE.md itself stays as it is (a test).
- **Compact clip file** (`pipeline/compact.py`, `dataFile`; INTEGRATION "Compact clip files"): the clip as `BakedClip` JSON, quaternions to 5 decimals and translations to 0.1 mm, raw DEFLATE (`NSData.decompressed(using: .zlib)` reads it), about 4.6 kB per second, 1/12 of the USDZ. It decodes with the types an app has for motion files. Rejected: 4 decimals (0.0106°, past the test's 0.01°); 16-bit floats or integers without `w` (half the size, but a format of our own and errors of 2.5° and 0.6°). Checks: a test holds every frame to the baked clip within 0.01° and 0.1 mm; RealityKit check 16 plays the files at every frame and halfway between against the USDZ (0.001).
- **Open:** the flat group in Xcode is untried in a project.

## 25. The crease of the hip (2026-11-25)

- **Cause:** pectineus kept its length but lost its volume with the hip bent deep. A point the share t of a turn θ carries about the joint moves square to its distance r; where t grows along that motion the tissue is driven into itself, its volume going as 1 − θ r ∂t/∂s. The field hands pectineus from pelvis to thigh along that path, on the inside of the bend, so past about 80° it folds flat or inside out. In-between joints split θ but not the path (§9).
- **Fix:** pectineus takes half its hand-over by its distance from the hip (`binding.outward`, `skin.outward`): the thigh's share grows from 0 at its point nearest the joint to 1 at 0.9 of the way to its farthest, and the share is the mean of that and the field's; it is evened out with its neighbours. The hip bone holds the tissue on it (`binding.hold`), which takes it out of rectus femoris and the deep rotators.
- **Rejected:** the hip's in-between joints handed out after the evening out; pectineus by `along`; `joined` 0.08–0.14 (adductor brevis inside out); more rounds of evening out; a field that conducts more round the hip; pectineus by distance alone (its origin leaves the pubis; a ribbon in deep bends); by the place across the hip or the distance from the flexion axis, adductor brevis or longus, or rectus femoris by distance (the squat's crossings past 2 %); the femur holding its tissue (more flips); the hip bone holding the origin while the rest turns (spikes along the pubis).
- **Open:** the fold of the surface in the crease (§31); adductor brevis at the far corner; a pectineus that keeps its shape, which needs a joint aiming from the pubis at the femur, and the lighter model's 76 joints are spent.

## 26. Clips made in the viewer (2026-11-25)

- **Rules** (interface in viewer/DESIGN.md): "New move" or "Edit move" in the Moves tab; keys are own poses at times to 0.01 s, marked `pass`, reordered or removed; a key's pose is made for the clip (`<clip>_1`, …, every joint to 0.01°) unless taken over unchanged from a key; holds (pins included) and `reach` sit on the keys, the poses carry none; a key's row shows its pose kept by the clip's holds at its time (`Holds.keep`); after every change the clip is played by `playClip`; "Save file" writes clip and poses into the open file or `<clip>.motion.json`; the debug state records `making`.
- **Letting go:** the chosen key has rows "Lets go" with a switch for each place it holds on something (viewer/DESIGN.md); what the format refuses (§33: the last key and a place not held; §37: a flight that comes down on pins alone or ends in no hold) is refused in the clip maker before the clip fails, the last two with the runtime's reason; letting go of all a key holds is allowed (§37). What a key holds is read from the clip as played, before its own letting go, and the own pose a key goes to holds all of it, so that putting it back keeps the key valid.
- **Tests:** `tests/data/viewer-clip.motion.json` is written by `state/making.test.ts`, baked by `tests/test_viewer_files.py` and held by `making.test.ts` to the pipeline's frames (0.01°, 0.1 mm). A clip made in the viewer is judged as any file is (a half squat as a frame of two keys fails balance, as in §20).
- **Known limit:** where a leg reaches with its knee within about 0.1° of straight, the feet barely set its bend, and the runtime and the pipeline stop up to 0.019° apart on the shin (4 µm at the root); it is the reach solve's, in both.
- **Open:** `hop`, `lift` and `checkAt` are kept, not set; setups are not made in the viewer; a key's pose takes the clip's name.

## 27. Arms that reach (2026-11-26)

- **Steps:** a limb's step is the least-squares step plus the way towards the frame's angles; where it turns an angle more than 0.2 rad, or leaves the residuals further off than before and than 10⁻³, half the step is tried, up to 12 times, else the solve ends. The fixed point is unchanged. Unbounded steps through a near-singular derivative sent every angle to a bound. Rejected: capping the step alone (the direction is wrong too), damped least squares (§17).
- **Failing clearly:** a limb more than 5 mm off a target or 3° off the turn it keeps stops the pipeline with the limb, place and pose or frame; `Holds.pose` and `Holds.clip` throw the same; `Holds.reach` and `Holds.keep` (dragging) do not.
- **Arms:** `reach: [upper_arm]` bends upper arm, forearm, radius and hand (8 angles) to the hand's one held anchor (`flat_palm` or `palm`). The shoulder blade keeps the frame's turn (re-applying the rhythm would move the shoulder with the angles being solved); written back by `Rig.anglesOf`, the blade's own angle takes the difference.
- **What a hand keeps:** on a line its angle to the bar, free to roll; on a plane (a pose by itself) its tilt, free to turn about the normal; on a point or pinned its whole turn. A palm is as flat as the pose lays it (a rule would need the palm's normal as anchor data). In a clip the anchor is pinned where its hold begins.
- **Placement:** holds of reaching limbs weigh 10⁻³ beside the others, so the root meets the others first (alike where all or none reach, so nothing placed before changes); where a limb still ends more than 0.1 mm off, root and limbs are solved together (a metre counting as a radian). Rejected: placing the root again round after round (it stalled).
- **Speed** (runtime): the Jacobi decomposition skips columns near underflow, keeps its result for the halvings and runs on typed arrays: 11 times faster, bit-identical.
- **Fixture:** the public pose `pike` (`rig/motion/pike.yaml`, on the balls of the feet because with the heels down the ankle's 35° stops the descent) and the clip `pike_push_up` in `tests/data/`, baked and checked by a test, not released: the lighter budget has no room (§32, §14 item 29).
- **Open:** the palm's normal as anchor data; an arm reaching a place on the body.

## 28. More anchors (2026-11-26)

- **Anchors** with a point on the skin, a region and `within`: `seat` (the sit bones, 6 cm), `forearm` (5), `foot_edge` (7), `shin` (10), `instep` (5), `ankle` (3), `forehead` (4), `hand_back` (4), `fist` (3), and the region `hips_front`. Each point is the skin vertex furthest the way the part rests, within 4 mm of the skin (a test). `seat`, off the middle on the pelvis, exists as `seat_r` and its mirror `seat_l`.
- **Crown and back of the upper arm** (2026-12-02): `crown` (the top of the head on the midline, 4 cm: what a headstand rests on) and `upper_arm_back` (the triceps, 60 % of the way from shoulder to elbow, 10 cm, a twin for each side: what a knee is held on in a tripod, `knee: {anchor: upper_arm_back}`). Its skin lies 2.4 mm off the point with the elbow bent 90 (the triceps bulges), a test.
- **Fixture** `tests/data/headstand.yaml`: a headstand on the crown and both palms, and a tripod, the same arms with the knees on the upper arms, thighs folded 124 (easy 120, limit 150); every check of `pipeline motion` passes on both models, the centre of mass at least 58.3 mm inside, the knees 2.5 mm (full) and 2.7 mm (lighter) off the arms. A knee's place is narrow (1 degree of the thigh's abduction moves it 8 mm), and the lighter model's contact is read from its vertices, 9 mm apart on the arm: the first fit, 1.1 mm off on the full model, read 9.1 mm on the lighter (limit 5).
- **`facing`**, a new anchor entry: the direction out of the body at rest, by which holds on the body are judged and an app can lay a part down.
- **Limb on limb:** `{anchor: <name>}` holds a point on another anchor of the same body (the same side when unnamed). It moves nothing, since the root cannot bring two places of one body together; the pose meets it by its angles. `anchor`, as YAML reads `on` as true. Judged: within 5 mm of the other place's surface, the tissue at most 15 mm under it, facing each other. A limb crossing another unheld is not judged.
- **A file's own anchors** (`anchors` in the form of `rig/anchors.yaml`, the rig's names refused) are read by the pipeline, schema, runtime (`placesOf`, `Holds.define`), Swift types and the viewer's library.
- **Balance** on all that touches the floor (§20); refitted for it: `planche` (root 92°, the weight 2 cm inside the hands), `front_split`, `pancake` (held by `seat` and `heel`). `hang: []` stops a base's limbs hanging.
- **Open:** rings, a flat palm on a parallette bar (a cylinder lets the hand roll), hands held on the body (met by angles only; not offered in the Joints tab), a body lying on its trunk (§14 item 25).

## 29. The shoulder (2026-11-26)

- **Teres minor and major** wrap the head of the humerus, and the field hands them over along that path, which a turn of 150° drives into itself (§25). Fix: both go by distance over the half nearest the joint, the far half staying on the blade (`binding.outward`, `span: [0.5, 0]`), left out of the evening out with their neighbours evened without them (`evened: false`); teres minor 0.17 → 0.88 of its volume at flexion 150 turned 60° out. Rejected: by distance and evened (no change); neighbours evened towards it (squat crossings past 2 %); the whole muscle by distance (the origin leaves the blade); bones holding the attachments (inside out); half by distance; the deltoid, clavicular pectoralis or coracobrachialis by distance (bone comes through, the crossings rise, or the muscle leaves the coracoid).
- **Abduction ends at 170:** the rest pose holds the arm 10.7° out, so 180 put the upper arm 51 mm in the head. "Limits hold" also fails a limb's own rotations at their ends where the upper arm or thigh lies more than 20 mm in the trunk.
- **Extension to −90** (`easy` −40) for the back lever; the blade turns down as the arm goes back. A body also tips it forward, which the rig cannot (it would turn about a line through the blade; the joints are spent).
- **No switch for weight-bearing arms:** a body turns the blade up with a raised arm loaded or not; weight changes how high and how far round it sits (`scapula.elevation`, `protraction`). A switch would change what the arm's angles mean from pose to pose in both runtimes and the Swift types.
- **Open:** coracobrachialis and the deltoid at the far corners (a joint aiming from origin to insertion would keep them, a budget for the owner); the blade tipping forward; the lighter model's shoulder.

## 30. Hands on a bar (2026-11-26)

- **Anchors**, each the middle of a bar of 14 mm radius as `palm` is, held on a bar's axis: `palm_heel`, the bar under the heel of the palm, a hand on top of a bar (the support of a muscle-up, dips); `false_grip`, the bar in the crease of the wrist flexed 55° (less opens the crease, more closes it on the bar). Both face out of the palm (`facing` as `flat_palm`'s normal); their regions are the hand's, the false grip's with the forearm's twist. A test holds the bar 0.3–1.3 mm into each.
- **On the bar** they turn by §27's rule; a clip changing from one to the other jumps by their 18 mm, so the muscle-up keeps `false_grip` through its support.
- **Fixture:** the muscle-up in `tests/data/muscle_up.yaml` (the chin-up is the example of a hand on a bar), its arms fitted so the hand keeps the hang's angle to the bar 1.5–2 mm off the body. On `palm` the drafted pull kept the forearm supinated and put the hands in the chest.
- **Not reached:** the transition with the elbows above the bar and the upper arms 40–55° behind the trunk: no arm within the limits reaches it with the hand at the hang's angle.
- **Grip check** ("grip on a bar", `pipeline/checks/holds.py`, in `pipeline all` and `pipeline motion`, both models): "anchors and props" judges only the held point, which a hold on the bar's line keeps on the bar for any turn of the hand, so this one measures, for every pose and clip frame that holds a bar (a cylinder) by `palm`, `false_grip` or `palm_heel`, the angle between the bar and the line of the hand it lies along: the knuckles (the rest positions of `index_01` and `little_01`) for `palm`, across the wrist (the hand joint's own x axis) for the other two; no new field in the metadata. In a clip it also measures how far a hand held on the bar's line slides along it (the range of the anchor's place along the bar between the frames it is held without a break). Limits from the examples: 30° and 5 mm. The chin-up is 1.2° off and slides 2.7 mm at most, the muscle-up fixture 12.1° (`false_grip`, `palm_heel`); 30° is 17.9° above that, and the knuckles stand 24° off square to the forearm, so a straight wrist on a bar square to the forearm (a hold the hand makes) is inside it; 5 mm is the miss an anchor may have. Fixture `tests/data/bar_along_fingers.yaml` (the wrist bent 40° off the chin-up's) fails it. Motion files from outside the repo that had 28 of their 79 poses and clips on a bar turned 30–90° or sliding 16–190 mm fail it; the same files today fail in 3 (one pose 77° off, two clips with the hand 189 mm along the bar).
- **Open:** the fingers keep `bar_grip`'s bend (the palm is one bone and cannot wrap the bar); another bar needs its own fit; rings.

## 31. The knee's fold, the hip's crease and inward turn (2026-11-26)

- **Knee:** popliteus lies 2–12 cm below the knee, and the field hands it over round the knee's axis, so a bend past 90° crushes it (§25); the upper calf stayed partly on the thigh. **Fix, full model:** popliteus, soleus and both heads of gastrocnemius are handed from thigh to shin by their place along the shin's bone (`binding.cut`, `skin.cut`): on the thigh up to the first number of cm from the knee's centre, on the shin beyond the second (popliteus −1 to 1.5, soleus −1 to 3, gastrocnemius −2 to 2). Popliteus keeps 0.85 of its volume with both knees at 145° and 0.84 at 160° (0.34 and 0.30 before). **Lighter model:** within 6 cm behind the knee, fading by 12 cm, the shin's share runs with the angle round the axis (`binding.fold`, `skin.folded`, `lite.py` only); flips with both knees at 145° 0.74 → 0.36 %. Rejected: by distance (popliteus left the tibia, the calf came in front of the shin; since then how far a structure strays from its bone is measured beside the checks); by angle on the full model (gastrocnemius through the femur); the bones holding their tissue; popliteus alone, or with soleus only (they cross).
- **Hip's crease with the thighs level:** a known limit (INTEGRATION). Rejected: iliacus and psoas or rectus femoris handed over at the hip's line; the angle round the flexion axis.
- **Inward turn:** `thigh.rotation` reaches −60 at `limit` for a back leg at 90/90 (`easy` −30); bent 150° and turned 60° in, tensor fasciae latae keeps 0.28.
- **Adductor brevis** at the far corner (bent 150°, turned 60° out): a known limit; the adductors lie on each other and go over as one, and other hand-overs move the loss to its neighbours.
- **Open:** the squat to thighs level as a clip (0.91 % flipped, 2.00 % crossing, lighter 1.22 %); both hips past 125° with both knees past 140° and working arms; adductor brevis; tensor fasciae latae bent and turned in; an inward range that shrinks with the bend (a combined limit).

## 32. Compact animations (2026-11-26)

- **GLB** (`pipeline/reduce.py`): a joint's rotations and the root's translation keep only the frames that interpolation of the keys round them cannot give back (the frame farthest off becomes a key until none is beyond the bound; slerp, linear for translation). Bounds 0.002° and 0.01 mm. A joint that never moves has one key; every joint stays keyed; repeated time and value arrays are written once in one buffer view. `verify.glb_clips` reads the clips back by the same interpolation, so every check judges what a player shows; `tests/test_reduce.py` holds the bounds (INTEGRATION "Animation").
- **USDZ:** one sample of every joint at the frames where any needs a key; the clips' places on the timeline stay. Little else is lossless: 75 of the 76 joints move somewhere, and the translations are one array of all joints.
- **Left** of the lighter model's budget (D5): GLB 0.69 MB, meshopt GLB 8.5 kB, USDZ 99 kB. The pike push-up clip would be 17 kB and about 100 kB over; it fits at 0.05° (joints off by up to 1.7 mm). glTF's cubic splines would shrink the GLB but not the USDZ. The choice is the owner's (§14 item 29).

## 33. Clips that travel and loops that close (2026-11-29)

- **Letting go:** a key's `let_go` (`letGo` in the public form; anchors named as in a hold, without a side both twins) lets go of anchors held at the key from the key's own frame on; the rest stays held, and a later key's hold takes them again: on a prop or the floor where the pose puts them, or by a pin where they come down. Before, a hold changed only at a key, so a foot lifted after a key stayed held until the key where it was already up. The key's frame is placed without the anchors let go and judged by the hold before as well (`held_frames`), so a hand or foot is judged at its place in the key's frame and is free after it. In the clip's `holds` the rest begins at the key's time, after the key's own hold where the key begins one: two entries can share a time. Refused: letting go of an anchor the key does not hold, at the last key, or of all a key holds (a clip with holds keeps one in every frame).
- **Rejected, letting go on the frame after the key:** the hold before is judged in the frame that begins the next, so the foot was judged one frame into its lift: 0.8 mm off the floor in a lift of 175 mm over 0.8 s, about 6 mm by the ease over 0.3 s. It also put times between the keys into `holds`.
- **Pins go on:** a key that takes its pose's hold keeps the pins of the hold before on the anchors that hold names on a prop or the floor; a hold written on the key ends them. Before, the pose's floor holds replaced pins set at an earlier key, and the shift the pins had given the body stayed: a clip on hands and knees outside the repo, pinned at its first key and its other keys taking their poses' holds, ended 139.8 mm from where it began, a knee 145.1 mm off its pin where the pins ended. Now its loop closes to 0.0 mm. Its palms then lie up to 97.7 mm off their pins: four pins on hands and knees whose distances the poses change cannot all be met; with its arms reaching (`reach: [upper_arm]`) every anchor is met (0.0 mm).
- **Pins of the first key** are set where the floor rule puts the first frame, not where the pose's own hold would; the clip above, with its arms reaching, lies 375 mm off balance. A file that should start pinned on its pose's targets takes the pose's hold at the first key and pins from a later key on.
- **Cases outside the repo** (`pipeline motion`), with `let_go` at the first key: a seated lift of one straight leg (thigh 108° → 133°, both heels held at the start): the heel 357.5 mm off the floor where it was still held → let go; loop 6.4 → 3.9 mm open (its lifted pose holds a sit bone 25 mm off the floor). A straddle leg lift (thighs 102° and 50° out, one to 122°): the heel 90.0 mm off and 37.5 mm into the floor → every anchor met, loop 0.0 mm; the heel still slides 15.0 mm on the floor as it comes down, a path of the file's own.
- **Runtime:** `planClip` (`viewer/src/engine/keys.ts`) does the same, and the reference data for ports has a clip `let_go`: a plank whose right ball is let go, lifted, and taken again by the plank's hold, which keeps the pins of the others. The clip maker sets a key's `letGo` with the rows "Lets go" of the chosen key, and keeps it when it puts a pose back (viewer/DESIGN.md, §26).
- **Fixture:** `tests/data/plank_step_out.yaml`: in a plank the right foot is let go, lifted behind, set down 227 mm out to the side and taken there by the floor, then lifted and set back: every check of `pipeline motion` passes on both models, the palms and the left ball keep their places, the loop closes to 0.0 mm. Its lifted poses bend the ankle so that the foot comes down without sliding: the stance check judges an unheld foot that touches the floor (3.2 mm, limit 5). No example clip: the release has no room (§14), and the fixture shows the function.
- **Open:** a leg or arm that reaches drops its bend in the frame its hand or foot is let go (not measured); a clip that leaves all its holds for a while, such as a jump to a bar.
- **Since §37:** the pins of the first key lie where its pose's hold puts the figure, a limb let go keeps its bend and lets it go by the next key, and a clip that lets go of all flies.

## 34. Lying on the front or side (2026-11-28)

- **Rest:** a figure held by `body` alone on a level plane (`pose.lying`) lies down to rest (`pose.rest`): set down on its lowest vertex in the tilt its angles give it, it rolls about the point of what touches (vertices within 1 µm of the plane) nearest the centre of mass seen from above, or about the edge that point lies on, the way that lowers the centre of mass, until one more vertex comes down, and so on until the centre of mass lies within the hull of what touches. Each roll lowers the centre of mass, so it ends: 2 to 8 rolls, about 20 ms a frame. The root keeps x and z of where the figure was set down. `Holds.rest` in the runtime does the same.
- **From its own tilt, every frame,** never from the frame before: the turn is a function of the pose, so the same pose rests alike in every frame and a loop closes (a side-lying clip outside the repo, the top arm opening and the chest turning 9°, held by `body` alone: 0.0 mm, no jump; held by `body` and `hips_front` as before: 11.8 mm). For the horizontal place, rejected: rolling about the pivots (7.7 mm of slide of the trunk's and legs' contacts over that clip against 10.1 mm with the root kept, and it needs state across frames in the clip's placement); fitting the contacts to the frame before or to the hold's first frame (16 to 18 mm: a limb the pose slides along the floor drags the body with it).
- **Only `body` alone:** every other hold keeps its rule, so nothing that stands, sits, kneels or hangs moves; a figure held by `body` and another place keeps the lowest point and turns to meet the other.
- **Balance** judges lying figures on all that touches (§20's exclusion of the trunk gone). Of the examples only the crunch failed: on the floor rule its centre of mass lay 34.2 mm outside what touched at the top. `supine_rest`, and with it `crunch_top` and the clip, are held by `body`: 86.2 mm inside, the pelvis rocking back by up to 8.8° as the trunk curls; `supine_rest` 123.6 mm, `glute_bridge` 245.3 mm.
- **Cases outside the repo** (`pipeline motion`): on the front, root 90, pelvis −10, one knee bent 130, held by `body`: −1003.4 mm (resting on a knee and a hand) → 167.6 mm inside, 15° further forward on chest and thighs; on the side, root `side_bend` 90, hips 60, knees 100: −697.7 → 42.0 mm; a supine twist with the pelvis turned −50: −119 → 75 mm; the side-lying clip above, whose legs and lower arm were fitted by hand to rest by `body` and `hips_front`, rests by `body` alone at 82 mm or more with no fit. Judged now and failing there: a kneeling fold held by one knee alone (−104.7 mm), a seated pose (−3.1 mm), the side-lying clip as held before (−1.6 mm).
- **Runtime:** the metadata lists `masses` (each segment's share, joint and offset, from `balance.describe`), so a port and `Holds` find the centre of mass of §20 without the table; without them `Holds` keeps the lowest point. Held to the pipeline by `supine_rest`, `crunch_top` and the crunch in `build/verify/holds.json`.
- **Fixture:** `tests/data/lying.yaml`, on the front and on the right side, and a clip lifting the top leg 30°: every check of `pipeline motion` passes on both models, the centre of mass at least 37.3 mm inside; the clip's first frame is the pose alone and its loop closes. No example of its own on the front or side: `supine_rest` and the crunch show the rule in the release.
- **Not added:** anchors on the chest, side or crown: the roll needs none (the crown is an anchor since §28).
- **Open:** a figure that lies and holds another place as well; soft tissue (the rigid figure rests on three or more vertices; what lies beside them stays as far off the floor as its shape keeps it).

## 35. The shoulder's far corners (2026-11-29)

- **Measured** (`pipeline space`, the arm's random poses a body reaches: the blade's own upward turn with the rhythm's within 60°, flexion and abduction not both past 90°): the full model fails in 2.3 % at `easy` (4 of 177 poses, coracobrachialis in all four) and 18.3 % at `limit` (30 of 164: coracobrachialis 14, the anterior deltoid 7, the posterior 6, trapezius middle 2, clavicular pectoralis 1), all by volume; the lighter model in 2.8 % and 10.4 %, all flips round the shoulder, most with the blade's own upward turn at 55–60°. Of the poses that also keep the limbs out of the trunk (the limits of "limbs out of the trunk") 0.6 % (1 of 156) and 14.2 % (18 of 127) fail, the lighter model 1.9 % and 9.4 %: three of the four that fail at `easy` put the arm in the trunk past its limit (80 mm at the corner where coracobrachialis turns inside out).
- **Cause:** within 5 cm of the joint the field leaves coracobrachialis 0.65–0.74 on the shoulder's in-between joints and 0.2–0.33 on the blade, so its origin follows the arm, and the evening out mixes the blade's turn with two thirds of the arm's; at the corners that blend folds it. The deltoid's parts are alike (0.3–0.4 on the blade near their origins).
- **Tried, coracobrachialis by distance** (`binding.outward`: on the blade over the fifth of the way nearest the joint, on the arm beyond 0.8 of it, evenly between): evened out with its neighbours it did not hold (−0.15 of its volume at the worst corner of `easy`, −0.05 before); left out of the evening out it held (`easy` 0 %, `limit` 11.0 %, at least 0.42 of its volume), but the armpit opened (see-through 0.159 % with the arms out to the sides, 0.005 % before, the limit 0.15 %). Moved three quarters of the way from the field's share, every example passes, but with the arms overhead the muscle runs from the coracoid down in a hook and up beside the neck, and shows between biceps and pectoralis in the normal view, where it was hidden. Half the way it lies right and holds (`easy` 0 %, `limit` 12.2 %), but the squat's crossings rise from 1.97 % to 2.03 % of the facing points in its worst frame, over the 2.0 % a clip may have, which left room for 6: 14 more at its bottom, against latissimus dorsi, triceps medial and clavicular pectoralis; other spans and blends with half the way or a little more add 10 to 16 there.
- **Tried, the stages after the evening out:** each vertex keeping its mean share of the arm's turn, carried by two neighbouring stages, as the hinges are staged: coracobrachialis worse (−0.25 at that corner, `limit` unchanged), though the flips round the joint fall (17.6 → 14.1 % at that corner).
- **Tried, the deltoid** (anterior and posterior by distance, with coracobrachialis at three quarters): `limit` 11.0 → 3.0 % (clavicular pectoralis and trapezius middle left), but the squat's crossings 2.26 % (0.3 to 0.9 of the way, half from the field's share, evened out) and 2.14 % (0.2 to 0.8, three quarters, not evened out).- **Known limits** (INTEGRATION): coracobrachialis and the deltoid at the far corners stay as they are. Handed over in stages, by the field or by distance, a muscle across the shoulder either folds at those corners or swings out in an arc; a joint aiming from origin to insertion (§29) would keep it straight. The squat's crossings, which bound every change there, are spread over many pairs (ribs through intercostals the largest, 16 of the 417 facing points that cross at its bottom).
- **Open:** the lighter model's shoulder (not started); contact in the measure of what a body reaches (§22).

## 36. Limits by what shows (2026-12-02)

The owner, before the app: a move that works and looks right must not come out invalid because a limit was set too tight, and a later run must tell that nothing broke. Most limits were the examples' worst plus a margin. Here each limit that motion files from outside the repo failed was stepped through (a ladder: the case's joints moved in steps through the limit), measured on both models and rendered, whole and in the closest view an app gives (0.9 m, §23), from more than one side; the tools are not versioned.

- **A frame of a clip is a pose:** the same body got two answers. The top of a hanging knee raise (hips and knees bent 110) flipped 0.95 % of the triangles: as a pose it passed (1.2 %), as a clip's frame it failed (0.8 %), and so on for the crossings and the lighter model's distortion. A frame is posed and skinned as a pose is, and rotations that change smoothly show nothing between frames that the frames do not (the stretch check measures jumps between frames). One set of limits judges both; the tighter clip limits had been set because the poses went to the ends of the ranges.
- **What the shares count:** flipped and distorted triangles are mostly folds that no view shows. Of the 1574 triangles the knee raise's top flips, 188 are met first by rays from 26 directions 2 mm apart. The share does not tell right from wrong: hanging with hips and knees bent to the ends of their ranges (150, 160) looks right at 1.90 %, both arms raised 170 to the side with the blades turned up 30 past their combined limit looks wrong at 0.94 % (holes at the blades). What shows of a fold, a face seen from behind, is what see-through counts, and it fails the blades (0.185 %).
- **See-through counts the views an app gives:** the rays of 8 of the 14 directions, those from 15° below to 60° above the orbit point (§23: level, and 35° from above); straight above, straight below and from 35° below no app looks, and from below the rays met the underside of a body on the floor. Fewer rays count more for each: a frame of a hang going over upside down, with a tuck, reads 0.157 % where its neighbours read 0.07 to 0.11 % (a few rays along faces' edges, no flaw to see), so the full model's limit moves from 0.15 to 0.16 %, under the first that looks wrong (0.185 %); the lighter model's stays 0.4 %. Seated with the soles together, hips bent 114, 51 out and turned 53 out, knees 137: 0.175 → 0.096 %, it looks right; bent 127 and 57 out: 0.239 → 0.187 %, a small dark nick on each buttock from behind, it keeps failing.

| Limit | Before: poses / clips | Now | Worst that looks right | First that looks wrong |
|---|---|---|---|---|
| flipped, full | 1.2 % / 0.8 % | 2.0 % | hanging, hips 150, knees 160: 1.90 % | none by its flips (the blades turned up 30, 0.94 %, fail see-through) |
| flipped, lighter | 2.0 % / 1.2 % | 2.4 % | hanging, hips 140, knees 150: 2.34 % | arms overhead, the blades turned up 60: 2.67 %, see-through 0.298 % passes |
| distorted, lighter | 3.5 % / 2.5 % | 4.1 % | hanging, hips 150, knees 160: 4.07 % | none by its distortion (the wrong shoulders 2.5 to 2.6 %) |
| distorted, full | 2 % / 1.5 % | 2 % | hanging, hips 150, knees 160: 1.68 % | |
| volume per structure | 0.3–2.6 / 0.4–2.6 | 0.3–2.6 | lateral deltoid 0.39: an arm out 80 and 45 behind, both forward 90, the chest turned 45 | at 101 out, 0.29: not plainly right (§35's corners); stays |
| facing points crossing | 3.5 % / 2.0 % | 3.5 % | hanging, hips 150, knees 160: 2.74 %, most ribs under the intercostals, which other muscles cover | none of the ladders reaches 3.5 % |
| see-through | 0.15 %, lighter 0.4 % | 0.16 %, lighter 0.4 %, of the views an app gives | going over upside down: 0.157 % in one frame; seated, soles together: 0.096 % | the blades turned up 30: 0.185 %; seated folded: 0.187 % |
| stance: the knee beside its foot (100 mm in, 50 out) | every foot held flat | feet that bear weight (§17) | seated, leaning back on the hands, the knees fallen to one side: 131.3 mm in, 105.0 mm out, the centre of mass 79.4 mm inside the seat and hands: not judged | the squat with the knees fallen together: 179 mm in, only the feet held: judged, fails |

- **Unchanged:** limbs in the trunk (20 mm, 10 mm), the ends of the ranges ("limits hold"), anchors and props (5, 5, 8, 15, 1 mm), the grip (§30), the stance (§17), the balance (10 mm), the lighter surface following (1 % over 10 mm), the stretch. Of the cases met, none failed them by a margin while looking right but one: seated with the knees fallen to one side, the lighter model's seat 7.9 mm above the floor (5 mm), its surface 4.8 mm above the full one's there and the full one 3.1 mm up; a fit that sets the full model's seat on the floor leaves the lighter one within the limit, so the fit moves, not the limit. Palms 23 mm in the floor on the lighter model (19.8 mm full; 15 mm) with the wrist at its −100: the heel of the hand sinks into the floor; it waits on the wrist's range. A seated pose whose centre of mass lies 3.1 to 3.8 mm outside what touches the floor cannot hold: it keeps failing.
- **Known limits that stay** (INTEGRATION): the blades turned up past their combined limit (holes, crumpled; one, the arms 120 out and 45 back with the blades up 60, passes the surface's checks); hanging with hips 150 and knees 160 fails the lighter model's flips at 2.66 % though it looks right, where the arms overhead with the blades up 60 look wrong at 2.67 %; the lateral deltoid at 0.29 and 0.26 of its volume (§35).
- **Now passing:** the squat to thighs level as a clip (0.91 % flipped, 2.00 % crossing, lighter 1.22 %; its crease looks as the squat's).
- **A failure names** its value, the limit, the frame and the structure with the most of it (deformation, crossings, see-through); the others named theirs.
- **The record** (`pipeline/record.py`): every run of the checks writes every value they measure, per example pose and clip and per model, the worst over the frames the checks sample, to `build/verify/values.json`; `tests/data/record.json` holds them as recorded, and `tests/test_record.py` fails where a value is worse than recorded by more than the noise or an example, a model or a measure is on one side only. `uv run python -m pipeline record` records on purpose; better values pass and may be recorded. Two runs here give the same values; with every rest position moved by one float32 step at random, as another machine's arithmetic may move it, the shares of distorted and flipped triangles changed by up to 2.5e-5 (one triangle of the lighter model), see-through by 1.5e-4 (rays along a face's edge), distances by 0.001 mm and nothing else, so a value may come out worse by about three times that (`record.NOISE`). 45 examples (38 poses, 7 clips) are recorded, with 4 to 22 values per example and model.
- **Fixtures:** `tests/data/limits_look_right.yaml` (the knee raise, the hanging tuck, leaning back from the bar, the seated soles, the open arm) passes `pipeline motion`; `tests/data/limits_look_wrong.yaml` (the blades turned up) fails it by see-through.
- **Not moved:** the joint ranges. Motion files ask for the wrist bent back past −100 (above), hip extension past −65, the hip's inward turn past −60 and shoulder extension past −90 (§29: the blade cannot tip forward).
- **Open:** the pose space's shares (§22, §35) were measured with the limits before and are not re-run; see-through on its 8 mm grid counts a few rays per direction and so moves between neighbouring frames (a finer grid or several offsets would steady it, at more time); flips that show only where a deep muscle is shown alone (isolate, x-ray) are not measured apart.

## 37. Clips that start pinned, let go cleanly and fly (2026-12-02)

- **Pins of the first key:** a key's own hold that pins and begins holding (the clip's first key, or the first after a flight) begins after its pose's own hold at the same time: the pose's hold places the frame, and the pins lie where it puts them (in `holds` two entries share the time). A key whose pose has no hold pins where the floor rule sets the figure down, as before. Before, the floor rule set every such first frame on its lowest point: the push-up pinned from its first key (`tests/data/push_up_pinned.yaml`) stood 822 mm off balance in its first frame, now 224 mm inside; a clip on hands and knees outside the repo 347 mm off, now 155 mm inside and 153 mm at least over all its frames. The example `push_up`, which takes the plank's hold first and pins from 0.2 s, bakes as before.
- **Holds that begin in the same frame** begin there in turn, each from where the one before puts the frame; before, only the last placed it.
- **A limb let go:** a leg or arm that still reaches but whose hand or foot a hold lets go of reaches in that frame as in the hold before; after it, each of its joints keeps the turn it had there on top of the frame's own rotation, let go by 1 − u, u = s² (3 − 2s) of the share of the time to the next key, so that by then it is the frame's own. Before, it dropped its bend in that frame: on hands and knees outside the repo the upper arm turned 15.1° and the hand 5.1° in one frame, and the palm, judged by the hold before there, lay 147 mm off its pin; now the arm turns at most 0.4° a frame up to the next key and the palm lies on its pin. The fixture `tests/data/pike_hand_lift.yaml` lets go of a hand bent 3.7° (dropped in one frame before), now at most 0.3° a frame beyond the keys.
- **The root where anchors are let go, or taken again on pins:** the frame is placed where the hold before put it, and the root goes to where the frame's own targets put it by the same ease up to the next key, in the directions of translation those targets fix. Before, a pike with bent elbows, its frame's palms off their pins (the root between where each alone would put it), moved its root 47.8 mm sideways in the frame the right palm was let go; now over 0.6 s. The turn is not eased; a hold taken on a target, not a pin, is met in its frame as before.
- **Flight:** letting go of all a key holds gives a hold that holds nothing (`{}`): its frame is the last on the ground, placed by the hold before, and the next hold begins as a clip's first, from where the figure took off. In between only gravity acts: the centre of mass (the table of §20) follows the throw a + (b − a) t/T + ½ g t (t − T), g = 9.81 m/s² down, from where it is in the takeoff frame (a) to where it is in the landing frame (b), in the keys' time T between them; the turn on the root goes from the one to the other at a steady rate (no torque; the change of the body's inertia left out); the root translation follows from the centre of mass and the frame's own pose. The fixture `tests/data/hop.yaml` rises 110 mm in 0.3 s and comes down where it left.
- **Times that do not fit a flight** are kept, and the throw fits them: it rises g T²/8 above the line between takeoff and landing (0.3 s: 110 mm; 0.5 s: 307 mm) and leaves at the speed it needs, in the hop 1.47 m/s up after frames that stop at the takeoff key, so the path bends there; keys that rise into the takeoff soften it. A catch on a bar needs the centre of mass still rising, T < √(2Δh/g) (0.22 s for a rise of 23 cm), or the hands come down onto the bar; a closed hand passes through a bar from below (13.8 mm into it in a trial), so the hands stay open until the catch.
- **What the checks judge in flight:** "anchors and props" no anchor, but the body against props and the floor in every frame; "stance" no foot, not even one within 1 cm of the floor; "balance" leaves the frames out ("in flight"); "grip on a bar" only hands held on one; the rest as in every frame. The takeoff frame is judged by its hold, the landing frame by its own.
- **Refused:** a clip that flies to its end, and a landing on pins alone (nothing places them).
- **Runtime and ports:** `Holds.clip` takes the keys' times and does the same; the reference data for ports has the clips `pinned_on_the_floor_rule`, `let_go_reaching` and `flight`, and its `pinned` and `let_go` start where the plank's hold puts them.
- **Not built:** a forward throw from the takeoff's own speed (it lands where it falls, and the landing hold would jump); the anchor let go kept in the root's placement with a fading weight (a hand lifting away would drag the root after it).
- **Open:** a limb whose `reach` ends (`reach: []`) still drops its bend at once; a hand or foot taken again by a limb that reaches is pinned where its key's pose puts it, on the floor or not (the check names the miss); the root's turn is not eased where anchors are let go; a flight keeps the takeoff's place in the directions its landing leaves free, so a jump does not travel across the floor; two hops between stances of different widths left a loop 37.7 mm open in a trial, the landings fitted by least squares.
