# human-muscle-rig — design

Status: **approved 2026-11-12** (decisions in §2); the vertical slice of §7 and the full body are built, their outcomes are in §8 and §9. Where the build departed from the proposal, §4 states what was built. Nothing is published; git is local only.
Evidence for licence statements is in [sources.md](sources.md). "Verified" below means I ran or read it myself in this session; everything else is marked as documented, reported by a research agent, or untested.

## 1. Proposal in brief

- **What:** a grey, stylised male écorché figure. Real, separately modelled muscles, bones and connective tissue, simplified and rigged entirely by script; the head is a smooth featureless form, because the source has no face muscles.
- **Scope:** this repo is the base, not the exercise library: the model and its functions (highlighting structures and groups, layers and display modes, muscles and tendons shown as activated or stretched, several at once (§11), the rig with its joints, limits and drivers, holds and equipment) and a few example poses and clips that show what the rig can do. The app makes the exercises, the routines and the movements for them.
- **Source:** BodyParts3D release 4.0 from the official archive, **CC BY 4.0** (verified at source). It is the only permissively licensed whole-body dataset of individual muscles; the open projects that ship rigged muscles all build on Z-Anatomy and are therefore ShareAlike.
- **Highlighting:** one palette texture. Each vertex's UV points at its structure's cell; an app recolours, hides or ghosts any muscle by rewriting a few texels. One draw call per layer, no custom shaders, same technique on RealityKit, three.js and Filament.
- **Formats:** GLB and USDZ, both written by our own exporters from one intermediate model, so skeleton, joint order and animation are identical. USDZ is authored directly with `usd-core`, not exported from Blender (verified end to end in RealityKit, see §3).
- **Licences:** code MIT, assets CC BY 4.0, one upstream attribution line.
- **Name:** `human-muscle-rig` (free on GitHub, npm, PyPI). "Open Anatomy" is an existing project (openanatomy.org), so the working directory's name was not kept.
- **Departures from your starting points:** MakeHuman is not in the main path (CC0, but it has no anatomy); Blender processes and renders but does not export; the abs and lats need a workaround (D1 below).

![BodyParts3D preview](img/bodyparts3d-preview.jpg)
*Preview renders of the raw 4.0 source data (headless Blender, pinned `bpy` 5.2.4): front, back with the latissimus dorsi gap, and the skin surface used for the shell. Contains BodyParts3D, © The Database Center for Life Science, CC BY 4.0.*

## 2. Decisions

**D1, the six missing muscles (the one real fork).** Release 4.0 lacks rectus abdominis, latissimus dorsi, internal oblique, transversus abdominis, quadratus lumborum and multifidus. Release 3.0 in the same archive has them, but the README and file headers shipped with 3.0 still say CC BY-SA 2.1 JP; only the database-level licence page says CC BY 4.0 (details in sources.md).

| Option | Result | Cost |
|---|---|---|
| **A (chosen)**: build on 4.0 and fill the gaps by script | Assets unambiguously CC BY 4.0 today. "Abs" are carved from the 4.0 external-oblique sheet, which already carries the six-pack relief; lats and the four deep muscles are generated over the underlying structures. | Generated lats look plainer than modelled muscle. |
| B: use 3.0 now, relying on the licence page | Complete, self-consistent anatomy immediately. | If DBCLS disagrees: relicense assets as BY-SA or rebase onto 4.0. 3.0 and 4.0 differ everywhere (4.0 is taller, with a moved pelvis and thorax), so mixing is not a simple swap. |
| C: accept ShareAlike (3.0 or Z-Anatomy) | Complete anatomy, less work. | Every adaptation of the model must be BY-SA. Buys nothing A cannot reach. |

Release 3.0 stays out for good (decided 2026-11-15): the model uses 4.0 only, and the missing muscles are built by the pipeline.

| Decision | Outcome |
|---|---|
| D2 name | `human-muscle-rig` |
| D3 copyright line | Robin Neubauer |
| D4 minimum iOS | iOS 18 for the integration notes; the assets themselves need nothing newer than iOS 15 APIs |
| D5 lighter model (2026-11-19) | To start, one simplified model, budgeted to render smoothly on recent phones (A15-class GPUs and newer); no lighter variant for now. At most 45k triangles, one mesh, material and draw call, opaque, no x-ray, the same palette; GLB ≤ 2.5 MB, meshopt ≤ 0.6 MB, USDZ ≤ 2.5 MB. The main training groups stay separate structures; deep muscles show as patches on the surface above them. Fingers stay visible, simplified (no mitten hands). |

## 3. What the research established

| Finding | Status |
|---|---|
| BodyParts3D licence page switched to CC BY 4.0 on 2025-02-27; the 4.0 README and DOI-registered data item agree. Mesh file headers still carry the old ShareAlike text and point to that page. | verified |
| The 4.0 meshes are artist-modelled and closed once duplicate vertices are welded (699 musculoskeletal meshes checked; 10 have a few non-manifold edges). That subset has 3.05 M triangles, so heavy simplification is needed. The skin surface is a smooth mannequin, a good shell source. | verified |
| Z-Anatomy is CC BY-SA 4.0 and its file also bundles NonCommercial parts. | verified |
| Of the projects you listed, the two with a rig (sphericalwave/anatomy-assets, human-atlas PR #1) and free-muscles derive from Z-Anatomy and are BY-SA; muscles-3d uses a BodyParts3D 3.0 mirror as BY-SA 2.1 JP; ORTHO-KINETICS has no clear licence; react-native-body-highlighter is 2D. None ships permissively licensed rigged muscles. | reported by a research agent from the repos' licence files |
| MakeHuman/MPFB2 assets are CC0 and scriptable, but contain no muscles or skeleton. | licence verified, content reported |
| RealityKit loads no glTF on iOS 26/27. | documented by Apple |
| A USDZ authored with `usd-core` passes Apple's `usdchecker --arkit` and loads in RealityKit with skeleton, skinning and animation; several meshes on one skeleton become one `ModelEntity` with one part and material each. | verified (macOS 27) |
| One animation per USD file. Slicing a single timeline with `AnimationView` works; so does posing through `jointTransforms`. The animation must be played on the rig entity, not the file's root. | verified |
| Rewriting a palette texture at runtime recolours parts; USD `opacity` gives a translucent layer over opaque bones. | verified |
| Blender's own USD exporter now handles skeletons, but exports one action, takes rest transforms from the current pose, and is not byte-stable between runs; its glTF exporter is not byte-stable either. | reported by a research agent that tested it |
| Limits to design for: ≤ 4 influences per vertex, ≤ 254 joints (Filament, Scene Viewer), ~100k triangles as the safe phone budget, vertex colours unreliable in RealityKit. | documented |

![Three renderers](img/three-renderers.jpg)
*The same shots from the pipeline's reference renderer, the GLB in three.js and the USDZ in RealityKit (offscreen). The spike that first proved the USD route became `pipeline/export_usd.py` and `tools/rkcheck`.*

## 4. Design

### 4.1 Model

One skinned mesh in four layers that share a skeleton. Each layer is one primitive and one material:

| Layer | Content |
|---|---|
| `muscles` | about 75 muscles per side, including training-relevant deep ones (iliopsoas, rotator cuff, piriformis) |
| `bones` | bones, costal cartilage, intervertebral discs |
| `connective` | Achilles and patellar tendons, IT band, linea alba, thoracolumbar fascia, main joint ligaments, tendon ends of muscles |
| `shell` | the head: smooth, no facial detail |

- **Structures** are the highlightable units, each with a stable ID such as `rectus_abdominis_l`. Muscles are merged or split to match training vocabulary: deltoid, trapezius and pectoralis major keep their three parts; erector spinae, small deep groups and the small muscles of hand and foot are merged; face and eyes are not in the model.
- **Palette:** 512 cells in a 2048×8 RGBA PNG. U selects the structure. V carries baked ambient occlusion, so muscle separation reads in flat grey without runtime AO and without vertex colours. Alpha per cell hides or ghosts a structure.
- **Modes:** normal (all opaque); isolate (alpha-test hides everything except chosen structures, e.g. iliopsoas on the skeleton); x-ray (chosen structures solid, all other soft tissue as a translucent veil over opaque bones).
- **Symmetry:** the left side is the mirrored right side: meshes, weights and IDs.

### 4.2 Rig and skinning

- 74 joints: root, pelvis, 5 spine, 2 neck, head; per side collarbone, shoulder blade, upper arm, forearm, radius (so pronation is anatomically right), hand, three joints per finger, two thumb joints, thigh, shin, foot, toes; and per side eight in-between joints (two each at shoulder and hip and for the turn of the forearm, one each at elbow and knee). Joint centres and axes are computed from the bone meshes and published in the metadata, so apps can pose in anatomical angles.
- Bones stay rigid: each follows one joint. Vertebrae and ribs follow a smooth blend along the spine.
- In-between joints take a share of their joint's rotation and carry the tissue round it, so a large bend happens in stages. Along the forearm the tissue is handed to them by its place between elbow and wrist, so it twists along its length when the radius turns. The shoulder blade's joint lies inside the chest, so the blade glides over the ribs when it turns, and the collarbone follows it. These rules are applied when poses are baked; they are in the metadata for apps that pose by hand.
- Soft tissue gets weights from one volumetric field diffused from the bone meshes through the body, restricted for some structures to the joints they attach to and evened out over each structure. One shared field means neighbours move together instead of interpenetrating. A muscle that passes beside a ball joint (tensor fasciae latae) is instead handed from the pelvis to the thigh by its place along its length (`along` in the catalog, §12). Linear blend skinning with 4 influences only, the common denominator of all target runtimes.
- Range of motion per rotation is kept apart from the rig (`rig/limits.yaml`) and exported with the joints.
- Rest pose: BodyParts3D's anatomical position. Y up, +Z forward, metres. Every pose carries the root translation that sets it on the floor.

### 4.3 Animation

Poses and clips are text files: anatomical joint angles, keyframes, easing. The pipeline bakes them at 30 fps, applies the shoulder rhythm, lets limbs hang where a pose says so (by gravity, resting against the body), and places the root so the lowest point touches the floor, or so that the figure stays on its equipment (§10). No mocap in v1: the common libraries are not redistributable (Mixamo) or non-commercial (AMASS); permissive sets can be retargeted later.

Examples, which also test the rig where it is hardest: the clips crunch and side bend (slice), jumping jack, a chin-up on a bar and a push-up (§12); the static poses front split, side split, pancake, deep lunge, handstand, planche, human flag and plank, among others. An app makes its own poses and clips at runtime ([INTEGRATION.md](INTEGRATION.md)); further examples come with the rig features they show, such as a handstand push-up.

### 4.4 Deliverables

Per release `vX.Y.Z`, as GitHub Release assets with `SHA256SUMS`:

| File | Content |
|---|---|
| `human-muscle-rig.glb` | float32 master: mesh, skeleton, one glTF animation per clip, default palette, licence in `asset.copyright` |
| `human-muscle-rig.meshopt.glb` | quantised and meshopt-compressed build for web and Android |
| `human-muscle-rig.usdz` | same mesh and skeleton, all clips on one timeline |
| `clips/<clip>.usdz` | one example clip each, played on the main figure |
| `human-muscle-rig.json` | structures (ID, palette cell, layer, side, group, names la/en/de, FMA IDs), groups with aliases for the free-exercise-db and react-native-body-highlighter vocabularies, joints, clip ranges, poses, equipment setups and anchors (§10); JSON Schema included |
| `NOTICE.md` | attribution to reproduce in apps |

SemVer on the contract: major for changed IDs, joint names, rest pose or palette layout; minor for additions; patch for mesh and weight fixes.

### 4.5 Pipeline

`fetch → ingest → normalise → gap-fill → simplify → rig → skin → shade → animate → export → verify → render`, one command, headless, cached per stage.

- Pinned: Python 3.13, `bpy` 5.2.4 (Blender 5.2 LTS as a pip module), `usd-core` 26.11, numpy/scipy via `uv.lock`; Node 24 with three.js r187, `gltf-validator`, glTF-Transform 4.5.1 via lockfile; Xcode 27 for the optional RealityKit check.
- A stage reuses its result in `build/` while its input files and the pipeline modules it imports are unchanged; independent pieces (structures in the geometry stage, weight solves) run in worker processes, and runs take turns through a lock in `.cache/`.
- Blender does mesh processing and reference renders; the renders and the import check are checks only and run with `--blender`. It does not export: the GLB writer and the USD writer are ours, which gives byte-reproducible output and one skeleton definition.
- Source data is fetched by URL with SHA-256 and never committed. The archive serves about 45 kB/s per connection and its terms forbid heavy load, so builds cache locally; I propose mirroring the source zip as a release asset when we publish (CC BY allows it).
- Names: Latin and English from curated tables cross-checked against Wikidata (CC0) by FMA ID; German curated, since Wikidata covers under half. Individual Terminologia Anatomica terms are public domain (verified).
- Viewer: Svelte for the interface and three.js for the figure, built by Vite into a static page for GitHub Pages: orbit, layer and x-ray toggles, group and muscle highlight, clip playback. pnpm manages the JavaScript side as a workspace.

```
catalog/   structures, groups, vocabulary mappings (YAML)
rig/       joints, poses, clips (YAML)
pipeline/  Python package, one module per stage
tools/     RealityKit checker (Swift), validators
viewer/    web viewer (Svelte, three.js)
docs/      design, sources, integration notes
```

### 4.6 Verification

- **Standards:** Khronos glTF-Validator, Apple `usdchecker --arkit`, JSON Schema for metadata.
- **Runtime truth:** RealityKit CLI check (joint names and order, clip ranges, parts) with offscreen renders; viewer screenshots through headless Chromium.
- **Skinning equivalence:** a numpy reference compared against UsdSkel's own bake, Blender's glTF importer and three.js; tolerance 0.5 mm.
- **Deformation per pose:** triangle stretch and inversion, per-muscle volume change, penetration depth against the rest pose, left/right symmetry, floor contact, joint limits.
- **Equipment (added with §10):** held anchors stay on their targets, and the body stays out of the props and the floor, in every frame of every clip and in every pose.
- **Budgets and hygiene:** triangle, joint, influence and file-size limits; every source has a NOTICE entry; two builds give identical hashes.
- **Renders:** contact sheets of every test pose from four angles, from Blender, three.js and RealityKit. I review them before they reach you.

### 4.7 Budgets (v1 targets, to be confirmed by the slice)

| | Target |
|---|---|
| Triangles | ≤ 120k total |
| Draw calls | 4, one per layer |
| Joints / influences | ≤ 80 / 4 |
| Texture | one 2048×8 palette |
| GLB | ≤ 8 MB master, ≤ 3 MB meshopt |
| USDZ | ≤ 12 MB |

## 5. Rejected alternatives

| Alternative | Why not |
|---|---|
| Z-Anatomy and its derivatives (Charleeh/ecorche, Open3DModel) | CC BY-SA 4.0; Z-Anatomy's file also bundles NonCommercial parts. Open3DModel's terms could not be read at source (expired certificate) |
| MakeHuman skin with painted muscle regions (as MuscleMapKit does) | Deforms best, but has no real muscles, no deep muscles, no bones. Kept as fallback source for skin weights |
| SMPL family, MyoSkeleton, Mixamo, DAZ | Non-commercial or not redistributable |
| Visible Human segmentations (Denver lower limb, CC BY) | Partial body, raw scan surfaces |
| Blender's USD and glTF exporters | One action per USD export, rest pose taken from the current pose, not byte-stable; a viable fallback, not the plan |
| glTF→USDZ converters (`usdcat`, `usdzconvert`, guc) | Lose joint names or skinning, or are unmaintained |
| Runtime glTF loader on iOS (GLTFKit2) | Single maintainer, binary dependency, no morph targets |
| One mesh or material per muscle | ~150 draw calls and bone uploads per frame on Filament |
| Vertex-colour or custom-shader highlighting | Vertex colours unreliable in RealityKit; shaders are per-engine code |
| Draco | Heavier decoder, no animation compression; meshopt covers the same runtimes |

## 6. Risks

| Risk | Mitigation |
|---|---|
| Separately skinned muscles deform badly in extreme poses (overhead shoulder, splits) | Shared volumetric weights, twist joints, scripted shoulder rhythm, automatic deformation metrics. Fallbacks: weights transferred from the MakeHuman rig, per-muscle origin/insertion weighting, corrective blend shapes. Shoulder is the first target after the slice. |
| Procedural lats look wrong | Shown in the slice from several angles; accepted in the slice review |
| ~120k triangles not enough for ~150 muscles plus bones | Measured in the slice; the owner accepts more (review of 2026-11-12) |
| Palette behaviour on a physical iPhone (sampler, mipmaps) untested | 4-px cells are exact under bilinear filtering; on-device check in your app before release |
| Hand-authored movements are slow to produce | The base ships only a few example clips; an app makes its own movements by posing from the joint metadata at runtime (`INTEGRATION.md`, with `viewer/src/engine/rig.ts` as the reference). CC0 mocap retargeting possible later |
| Upstream archive slow or gone | Checksummed cache, mirror as release asset |

## 7. Vertical slice (scope)

Torso and core only: pelvis, spine and ribcage, with the shoulder girdle and upper arm bones as unposed context; the trunk muscles (abdominal wall, back extensors, lats, serratus, pectorals, trapezius); linea alba and thoracolumbar fascia. All six gap muscles are included so you can judge route A. Clips: crunch and side bend. Output: GLB, USDZ, metadata, viewer, every check in §4.6, and contact sheets from all three renderers, followed by a review before the full body.

## 8. Slice outcome (2026-11-12)

![The trunk slice in the web viewer](img/slice.jpg)

What the slice confirmed, changed or left open. Numbers are from `pipeline all`.

| Topic | Outcome |
|---|---|
| Size | 57.5k triangles, 3 draw calls, 7 joints. GLB 2.2 MB, meshopt GLB 0.47 MB, USDZ 1.5 MB, clip files 15 to 18 kB. |
| Skinning | OpenUSD, Blender's glTF importer and three.js reproduce the pipeline's reference positions to 0.001 mm (0.09 mm for the quantised build); RealityKit matches the joint rotations to 1e-7. |
| Deformation | In the worst frame 0.024 % of triangles are distorted and 0.007 % flipped; abdominal structures lose up to 25 % volume on the inside of a bend, which is what linear blend skinning does. |
| Reproducibility | A full rebuild gives byte-identical files. |
| Route A | The carved abs read well. Generated lats and lumbar fascia form a plausible back; the lat's tendon to the humerus is still missing and comes with the shoulder. |
| Geometry (changed) | Soft tissue is not simplified mesh by mesh but partitioned on one voxel lattice and re-meshed. Neighbours tile without gaps, and generating a missing muscle is a voxel operation. |
| Skin weights (refined) | The shared field alone tore the belly: six joints contribute there and four influences cannot hold them. Two fixes: structures are limited to the joints they attach to (the abdominal wall follows pelvis and rib cage only), and surplus influences are folded into neighbouring joints of the skeleton instead of being renormalised. |
| Shading (added) | Besides occlusion, the palette shade bakes a darker line where two muscles meet. |
| Clips (added) | One USDZ per clip works in RealityKit and is shipped next to the single-timeline file. |
| RealityKit recipes (found) | Isolate needs a separate opacity mask texture; animations must be played on the rig entity. Both are in `docs/INTEGRATION.md`. |
| Open | No run on a physical phone yet. |

### Review of the slice (2026-11-12)

| Note | Outcome |
|---|---|
| Deep muscles did not show when highlighted in x-ray | X-ray now draws highlighted structures solid and everything else as the veil, in the viewer, the reference renders and RealityKit (there with a second instance of the figure). A new check requires every highlighted shot to show its highlight in every renderer. |
| Internal oblique and transversus were torn | Generator fault. Both are now layers of constant thickness under the external oblique, unrolled around the trunk axis, hole-free. |
| Latissimus lay over teres major | Wrong. The sheet now ends below teres major, and a band winds round its lower border to the front of the humerus: the tendon that was missing. |
| Thoracolumbar fascia looked like a lower-back muscle | It is the fascia, correctly labelled; the lower-back muscles lie under it, so highlighting them showed nothing. Structures can now name a `surface` that lights up with them in the normal view; erector spinae names the fascia. |
| Generated lats, triangle budget | Accepted by the owner: route A stays, and the 120k triangle target is not binding. |

## 9. Full-body outcome (2026-11-15)

Numbers are from `pipeline all` (6 minutes including geometry, 3 from built geometry).

| Topic | Outcome |
|---|---|
| Size | 257 structures, 166k triangles, 4 draw calls, 56 joints. GLB 6.6 MB, meshopt GLB 1.4 MB, USDZ 4.6 MB, clip files 44 to 118 kB. |
| Checks | 14 of 14 pass. Skinning: OpenUSD, Blender's glTF importer and three.js reproduce the reference positions to 0.001 mm (0.16 mm for the quantised build); RealityKit passes its 9 checks. 42 shots agree in the three renderers. |
| Deformation | Worst clip frame: 0.5 % of triangles distorted, 0.4 % flipped. Worst pose (pancake): 1.1 % and 1.1 %. Single structures lose up to 60 % of their volume in the deepest bends (pectineus in the front split, popliteus behind a bent knee). |
| Structures apart | Surface points of neighbouring structures that face each other in the rest pose are followed through every pose. In the worst clip frame 1.0 % of them cross by more than 2 mm, in the worst pose 2.0 %; most of what is left is ribs against intercostals under the shoulder blade. Before the weights were evened out together it was about twice that. |
| Range of motion | At the ends of the ranges in `rig/limits.yaml`, at most 10.5 % of the triangles between a joint and the rest of the body are distorted (arm straight overhead) and 16 % flipped (knee fully bent). The mesh degrades gradually; no rotation has a point where it breaks. |
| Budgets (changed) | The 120k triangle target was given up with the owner's consent; the check allows 180k. 56 joints instead of the planned 70: in-between joints do the work of twist joints. |
| Shoulder (changed) | A shoulder blade turning about its joint with the collarbone swung up to 11 cm off the ribs with the arms overhead. Its joint is now a point inside the chest, behind the part of the blade that lies on the ribs; the collarbone has no rotations and follows the acromion (about 1 cm of error in its length at full elevation). An arm raised behind the trunk turned the blade up like any raised arm; now the rhythm also measures how far the arm points behind the plane of the shoulders and takes that off twice, so the blade turns down: 11° with the arm 60° back, where 60° forward turns it 10° up. |
| Arm behind the body (added 2026-11-18) | `flexion` is the outermost rotation of the upper arm, so it turns an arm held out to the side about itself: up to 90° of abduction the elbow got at most 18° behind the plane of the shoulders, where a doorway chest stretch takes 30 to 45°. Measured since: the three rotations do reach there, by lifting the arm past the side and bringing it down backwards (level and 40° back with the forearm upright is flexion 86, abduction 122, rotation -2), but no one writes a pose that way, and some such arms (45° back, turned 60° inward) lie outside their limits. The upper arm now has a fourth rotation, `horizontal`, outermost, about the trunk's vertical: abduction 80, horizontal -40 is that arm. At 0 the others keep their meaning, so all files but the metadata stay byte-identical. Range -45 to 90 (AAOS, Kapandji): across the chest from the side (135) the arm comes round a quarter turn twisted and the front of the deltoid keeps 0.24 of its volume, so the rest of the way is taken from flexion (flexion 80, horizontal 45 keeps 0.66). The shoulder rhythm still turns the blade up with the arm at shoulder height swung back, but less the further back (18° at the side, 10° at 40° back, 6° at -45): its term for an arm behind the trunk was made for one hanging back. The example `doorway_stretch` (right forearm upright, arm 42° back, blade drawn back 10°) flips 0.13 % of the triangles, the lateral deltoid keeps 0.45 of its volume and the posterior deltoid lies 10 mm in the back. |
| Skin weights (refined) | Tissue within 12 mm of the shoulder blade is fixed to it, unless another bone is nearer. Weights are evened out over all soft structures and the bones together, so neighbours agree where they touch; evening out each structure by itself removed as much distortion but let neighbours sink into each other. Limbs that merely touch (arm on flank) exchange no weights, except within 6 cm of the shoulder joint and 10 cm of the hip joint, where trunk and limb are one piece of tissue. The humerus holds the tissue lying on it: within 2 mm of the bone it takes the bone's weights and keeps them while the weights are evened out (fading out to 6 mm, and not where another bone is nearer); evened out like the rest, the rotator cuff kept only part of them and the head of the humerus came through it with the arm raised. Below the elbow the weights are divided between ulna and radius by the place along the forearm, not by the nearer bone: tissue at the elbow stays, tissue at the wrist turns with the hand, and two in-between joints take the twist in stages. Blended by the nearer bone, the flexors were crushed between the bones when the radius came round the ulna: with the forearm fully pronated (-165°) flexor carpi radialis kept 0.13 of its volume and the supinator turned inside out with the elbow bent; now the smallest is 0.74 (0.43 with the elbow bent 140°, pronator teres), and 1 % instead of 13 % of the triangles round the joint are distorted. The bones do not twist: over the far half of the forearm the shaft of the radius lies 1 to 2 cm from the axis it turns about, and it moved up to 17 mm through tissue that had turned only half as far, and showed. The tissue now turns fully over the far third (`twist: [0.1, 0.7]`, before [0.15, 0.9]); fully pronated, radius and ulna show on 0.24 % of close-ups of the forearm from six sides instead of 0.43 % (0.15 % unturned), mostly the head of the ulna at the back of the wrist. Left-side weights are exact mirrors. |
| Poses (added) | `hang` lets a limb hang by gravity and rest against the body, tested against surface points of the posed model. `stand` is the relaxed stance with the palms to the body. |
| Hands, feet, head (changed) | Planned as smooth shells. Hands and feet are now anatomy from the source, including 12 merged groups of small muscles. The head stays a closed form in the muscle grey, because release 4.0 has no face or chewing muscles. It is shaped like a lay figure's: the rounded convex hull of the skin round skull and jaw without the skin of the face, so no eyes, nose, lips or ears show. |
| Gaps closed | Larynx and trachea, pelvic floor, patellar ligament (carved out of rectus femoris). Sheets thinner than a voxel are voxelised by their surface. The iliotibial band left the skin surface in two places and was clipped there; it is now laid against the skin and wins the voxels it shares with the muscles beneath. |
| Folds (measured 2026-11-18, not fixed) | Flipped triangles are the folds. Behind the knee they sit 2 to 5 cm behind and 1 to 6 cm below the axis, in the upper calf, where the tissue passes from the in-between joint to the shin faster than a bend that deep allows; in the armpit they are the front of it (pectoralis major, deltoid), and with the arms overhead about a third more come from the shoulder blade gliding over the trunk (serratus, erector spinae). For the squat this means: to parallel (knee 125°, hip 105°, arms forward) 0.83 % of the triangles flip, just over the 0.8 % a clip may have (0.64 % with the arms down), and popliteus keeps 0.41; at 115° 0.74 %; a deep squat (141°) flips 0.99 % and leaves popliteus 0.36, so it fails as a clip. The deep lunge passes as a pose. Tried without gain: two in-between joints at the knee (up to 11 % more flips, and popliteus keeps less), a sharper hand-over at knee and shoulder (7 % more in the squat), three in-between joints at the shoulder, `joined` 0.04 or 0.09 at the shoulder. `joined` 0.07 to 0.08 at the hip instead of 0.10 takes 6 to 9 % of the flips out of squat, lunge and pancake, but brings gluteus medius back through the iliotibial band in the side split (13 points a side, 10 mm deep). A smaller shoulder rhythm (share 0.28) removes 14 % of the overhead flips and a quarter of the crossings, at the price of a blade that turns only 36° with the arm straight up. Skin weights alone go no further; what helper joints and corrective shapes do is in the next row. |
| Arms overhead, elbows bent (measured 2026-11-18, not fixed) | The poses `overhead_elbows_bent` (arms at 165° of flexion, elbows at 90°, as at the bottom of a handstand push-up) and `overhead_triceps_stretch` (one arm at 175°, the elbow at 150°, the hand behind the head) pass every check, even at a clip's limits: 0.72 % and 0.45 % of the triangles flip (`arms_overhead` 0.70 %), the smallest volumes are 0.64 (teres minor) and 0.46 (pronator teres), 1.28 % and 0.95 % of the facing points cross, and no limb enters the trunk. A clip goes over the 0.8 % only deeper: arms at 180° with the elbows at 120° flip 0.84 %, at 165° with 140° also 0.84 %, and an arm at 160° turned 40° outward with the elbow at 90° 0.83 %, leaving teres minor 0.31 of its volume. Of the 581 flips on one side of `arms_overhead`, 157 lie between shoulder blade and trunk alone (serratus, erector spinae, intercostals, trapezius), the rest where the arm's in-between joints meet arm and blade (pectoralis major 150, deltoid 81, rotator cuff 74, biceps and coracobrachialis 55); with the blade held still the pose would flip 0.49 %. A fold forms where tissue at distance r from the pivot turns by θ over a hand-over shorter than θ·r. In-between joints split θ but do not lengthen the hand-over, which is why more of them never helped. Tried as helper joints that an app poses like the in-between joints: a helper that pivots at the crease (in front of, above, behind or beside the shoulder, with the in-between joints' tissue within 5 or 8 cm) shortens r on one side of a ball joint and lengthens it on the others: from 2 % fewer to 22 % more flips round the shoulder; behind the knee it takes the squat to parallel from 0.85 to 0.82 % while popliteus falls from 0.41 to 0.34 of its volume. In-between joints for the shoulder blade: 0.71 %. The one with gain: in `arms_overhead` the arm turns 150° against the blade, 123° of it about the humerus, because it reaches up by flexion while the blade turns about its own normal. With the in-between joints taking only the swing (the shortest turn from the bone's rest direction) and the twist beyond 30° handed along the upper 40 % of the humerus to two joints that take it in stages, `arms_overhead` and `handstand` flip 0.48 %, `chin_up_hang` 0.50 and `overhead_elbows_bent` 0.52, but the humerus turns inside tissue that no longer turns with it, up to 15 mm through triceps lateralis and teres minor; holding the tissue on the bone (within 6, 12 or 20 mm) shears it and brings the flips back. Corrective shapes: a Delta Mush target per structure at `arms_overhead` flips 0.63 % and doubles the crossings (2.1 %), because each structure is smoothed alone. A usable shape needs a target solved with its neighbours, and a driver over the whole turn of the shoulder (flexion and abduction overhead differ by a half turn about the humerus) that the app evaluates every frame, besides morph targets and their weights in both formats. Nothing ships. Helper joints remain the mechanism with less work for an app (they travel in the skeleton of every format); the swing and twist split is the candidate once the tissue on the humerus can turn with the bone without shearing. |
| Ribs under the shoulder blade (measured 2026-11-18, not fixed) | Over the 19 poses, ribs come through the intercostals at 284 facing points, at most 11.6 mm deep. The intercostals on the ribs take 15 to 47 % of the shoulder blade's weights through the shared field, and one field cannot let the blade slide. Tried and rejected before: intercostals rigid with the ribs, the ribs holding their tissue, half that hold, eight rounds of evening out, `joints: [spine]` for the intercostals. The next mechanism to try: give the shoulder blade and the muscles on it a region of the field of their own, as `limbs` does for arm and flank, but with the blade's bone conducting only into that region, so that the serratus slides over the intercostals instead of dragging them along. |
| Open | Folds in deep bends and the ribs under the shoulder blade (both above); they bound the movements an app can play. The run on a physical phone is the app's. For the base: the rig features an app's movements need (elbows bent past 120° with the arms overhead in a clip; pivoting on pinned hands, flat-palm, knee, back and wall contacts are in §12). The example clip `handstand_push_up` (§12) does not come near the bound above: at the bottom of a real press the arms are at about 80° to the trunk, not overhead as in `overhead_elbows_bent`, and with the arms past 145° its elbows bend less than 25°. |

### Review of the full body (2026-11-15)

| Note | Outcome |
|---|---|
| Standing poses held the palms forward | That is the anatomical position the rig is bound in. Standing poses now build on `stand`: forearms turned, palms to the body. |
| In the side bend an arm went into the body | Arms followed the trunk rigidly. They now hang, and the arm on the stretched side rests against the flank. |
| Shoulder blade looked wrong with the arms overhead | See "Shoulder" above. |
| Head, hands and feet looked like another model laid over the figure | They were skin shells. Hands and feet became anatomy; the head took the muscle grey. |
| Gluteus medius went through the iliotibial band in the jumping jack; other muscles sank into their neighbours | Two causes, see "Skin weights": the break between limbs also cut the hip and shoulder muscles apart, and each structure's weights were evened out by itself. A check now guards it ("Structures apart"). |

## 10. Equipment and anchoring (2026-11-16)

Until here every pose and every frame of a clip was set down with its lowest point on the floor. Movements on equipment need more: a figure that hangs from a bar, sits on a box or leans on a wall.

| Topic | Design |
|---|---|
| Equipment | Named **setups** of props in `rig/motion/`: boxes, and cylinders along a model axis, in the figure's world (metres, the floor at y = 0). They are listed in the metadata (`setups`) and ship as a GLB and a USDZ of their own per setup (`dist/setups/`), not as geometry in the figure's files, and a runtime loads the one on stage. The figure's exports, their validators, the 4 draw calls and the per-clip files stay as they are, and every clip can have its own equipment. Baked into the figure's files, the props of all clips would show at once, the RealityKit check for exactly one model would fail and the viewer's picker would hit them. |
| Anchors | `rig/anchors.yaml` names places on the body: a point that moves with a joint (`palm`: the middle of a bar in the closed hand), a region of the surface (what is bound mostly to some joints), or both. On paired joints they exist per side. |
| Holds | A pose, or a key of a clip, carries a `hold`: which anchor stays on which target. A cylinder holds a point on its axis, free to slide along it or at one place of it. A box face or the floor holds a point or a region on its plane. A `pin` keeps a point where it was when the hold began. A hold applies from its key until the next key that names one. |
| Placement | For every frame the root translation is the least-squares solution that brings the held anchors onto their targets (`pose.placement`, a 3×3 system), and where that leaves a hold unmet the root turns as well (§12); in directions that no hold fixes the root stays where the frame before left it. The result is baked into clips and poses exactly like the floor contact before, so no runtime plays them differently. Without a hold the floor rule applies unchanged. |
| Check | The 15th check, "anchors and props", reads the clips back from the GLB and the poses, holds, anchors and setups from the metadata, so it judges what an app gets. In every frame and pose: a held anchor is at most 5 mm off its target, the tissue round it at most 5 mm from the prop, and within the prop's extent (a hand not beyond the end of the bar); the body sinks at most 8 mm into a prop or the floor, 15 mm where it is held, because soft tissue gives way; a hold that ends is still met in the frame where the next begins; a looping clip ends within 1 mm of where it began. The body is measured at every vertex (a sample of every third saw 3 mm of a muscle 9 mm in the wall); the tolerances lie above the 2 to 3 mm by which the floor placement, which samples every third vertex, can miss the true lowest point. "Limits hold" checks every pose against the range of motion, the keys of clips included, whether they ship or not. |
| Renders | A verification shot of a pose or clip with a setup shows its equipment: the reference renderer draws the props solid in one colour (`prop_color` in `rig/shots.yaml`), and the picture is framed round figure and equipment together. The shot fixture `build/verify/shots.json` carries the shot's `setup`; three.js and RealityKit load the setup file for it, so all three columns of the contact sheets show the equipment. Shots without a setup are unchanged to the pixel. |
| Limits | No inverse kinematics: only the root moves. A pose that does not fit its holds (a seat too high for the legs) keeps the difference, and the build reports it. Clips stay in place: a looping clip returns to where it began. `hop` and `lift` belong to the floor rule and cannot be combined with holds yet. |

### The first movement on equipment

The setup `pullup_bar` (a bar 28 mm thick at 2.30 m on two posts), the pose `chin_up_hang` and the clip `chin_up` (2.8 s, underhand grip). Numbers are from `pipeline all`.

| Topic | Outcome |
|---|---|
| Hold | In the pose and in all 85 frames both palms are on the bar's axis to 0.0 mm: two hands at one height are something a translation meets exactly. The bar presses at most 1.8 mm into the hands in any frame (the palms; fingers 1.3 mm, thumbs 1.1 mm, measured at every vertex; 8.0 mm halfway up before 2026-11-19, below), and enters nothing else, and the clip ends on its first frame. The toes of the hanging figure are 24 cm above the floor. |
| Palm anchor | Found by search: the place where a bar of 14 mm radius touches the palm, about 3 cm from the knuckle joints towards palm and wrist; each finger of the pose `bar_grip` is bent until its three bones lie against that bar. The thumb goes beneath the bar. |
| Hand (found) | The line of the knuckles lies 24° off square to the forearm. Both poses bend the wrist towards the thumb (19° in the hang, 24° at the top) and bring the arms in, with the elbows in front of the chest at the top, so that the bar runs along the knuckles (within 1.2° in every frame of `chin_up`) and all four knuckles lie at one distance from it. |
| Fingers (found, fixed) | The fingers spiralled round the bar (owner, 2026-11-19). The four fingers bent as one row about one line, the line of their knuckles, and they are not square to it: the index finger lies 34° off square, the middle finger 22°, the ring finger 15°, the little finger 8°. Turned about that line, every bone keeps its share along it, so a finger bent round the bar wound along it like a screw and turned about its own length: the last joint of the index finger lay 31 mm along the bar from its knuckle, and the finger tips spanned 87 mm where the knuckles span 58. No line or angle of a row helps: only the line through a row's four joints keeps them together (the lines missed the joints by up to 9 mm already, and before 2026-11-18 the little finger's last bone floated 15 mm beside the hand). Each finger now bends at three joints of its own (74 joints instead of 56), each about the line of its row turned by the least angle that makes it square to the bone it moves, so a finger bends in its own plane; the chains `fingers_01` to `_03` give one angle to a whole row. `bar_grip` bends each finger until its bones lie against the bar, within 1.1 mm of it and at most 1 mm into it (index 65°, 75°, 20°; middle 75°, 95°, 15°; ring 80°, 80°, 20°). The little finger stayed 2 mm off the bar with its first bone and 5 mm with its last while the hands still turned on the bar halfway up `chin_up` (lying against it in the hang, it went 12.8 mm in there); since they no longer turn (below) it lies against the bar like the others (72°, 65°, 40°; 0.4 to 1.9 mm off it). In the hang and at the top of `chin_up` the middle and last joint of every finger lie at most 9 mm along the bar from its knuckle (31 mm before), the finger tips span 51 mm (87), and no bone parts from the one before it. |
| Elbow (found, fixed) | Bending the elbow cost pronator teres its volume: 0.34 of it was left at 140°, and a clip may go down to 0.4, so `chin_up` stopped at 120° with the chin below the bar. Most of the loss came from evening out the weights: it left tissue at the elbow on upper arm, in-between joint and forearm at once, and such a vertex is drawn towards the axis in a deep bend. The hinges, elbow and knee, now hand their tissue to the in-between joints after the evening out. Pronator teres keeps 0.49 at 140° and 0.47 at 145°, with the forearm turned as in §9 (popliteus 0.36 instead of 0.34 at 141° of knee flexion); the cost is a sharper crease, 30 % more flipped triangles round the elbow at 150°. Shoulder, hip and the twist of the forearm stay as they were: handed out after the evening out, shoulder and hip distort more (22 % more distorted triangles with the hip bent 150°), and the flexors of a turned and bent forearm keep less. `chin_up` bends the elbows to 140°. |
| Arms in the chest (found, fixed) | At the top of `chin_up` elbows and forearms lay in the chest, up to 19.5 mm deep: the upper arms came 20° in to lay the bar along the knuckles, and the forearms stood upright under the bar in front of the pectorals. "Structures stay apart" missed it: it follows only surfaces that face each other at rest. The check "limbs out of the trunk" fills the body of the rest pose on a 4 mm lattice, gives each cell to the trunk or a limb by its nearest vertex, and measures in every clip frame and pose how deep each point of a limb lies in the trunk, taken back into the rest pose by the skinning of the nearest trunk point; within `joined` of shoulder and hip it measures nothing. Upper arm and thigh rest against the body and may reach 20 mm into it (the hanging upper arm reaches 17 mm into the stretched flank of the side bend); from elbow and knee down 10 mm (9 mm where the forearm rests on that flank). The top now has the elbows 35° forward and drawn down, the upper arms 12° in, the shoulder blades 9° down, the trunk leaning back 8° and the head 30°, and the forearms turned 5° further palm-up, so that the knuckles keep within 6° of the bar as before. The forearms stand in front of the chest, at most 3.5 mm in it. The chin still clears the top of the bar by 3.2 cm (3.3 cm before, measured the same way), the face passes behind it, the hands stay where they hold the bar in the hang, and the middle of the body hangs under the bar. |
| Hands halfway (found, fixed) | Halfway up `chin_up` the hands slid 49 mm outward along the bar and turned 17° off it, and the little fingers went 8 mm into it. The hold keeps each palm on the bar's axis, and a translation meets two hands at one height exactly, but where along the bar a hand is and how it turns is up to the frames between the keys. Those compose what was interpolated apart: the shoulder rhythm turns the blade with the raised arm (50° in the hang, 2° at the top) and takes that turn out of the arm's own rotation, so that at a key the arm points where the pose says; between keys blade and arm are slerped each by itself, their product leaves that path, and the elbows swung out. Interpolating the arm together with its blade leaves 8 mm of the 49, but it changes every clip, and the handstand push-up, fitted to the present interpolation, would leave its pins by 10.7 mm. Instead `chin_up` has a key halfway, `chin_up_mid`, that it passes without stopping (`{pass: true}`: the keys between two that stop share one ease, and the joints follow a Catmull-Rom curve built from slerps; clips without such a key stay bit for bit as they were). It is fitted together with the hand angles of hang and top on the sampled frames: each hand keeps its place and only turns about the bar, at most 1.6 mm along it and 1.2° off its axis in every frame. Halfway the elbows are bent 91° and the upper arms raised 98°, and the head is tilted back 37°, further than at the top: on the new path the head came up under the bar and passed 12 mm through it; now it clears it by at least 16 mm. A key that stops halfway would fit as well, but the hands would halt mid-pull; fitted without one, hang and top alone needed the upper arms of the top 13° further forward and 12° further in and still let the hands slide 6.5 mm and turn 10°; even 2° more on the top's arms put its forearms 11.3 mm into the chest, so the top keeps its arms and only its hands change. |
| Grip (found) | The palm anchor is fitted to the underhand grip. Turning the forearm to the neutral grip (-90°) with the elbow bent 140° leaves pronator teres 0.47 of its volume (0.46 at 145°), so a neutral grip on parallel handles is open to the deformation check; the bar of this setup would press 12 mm into such a hand. |
| Open | The viewer keeps the holds a pose starts with but cannot change them. Not built: `hop` and `lift` together with holds, and clips that travel. Arms interpolated together with their shoulder blades in every clip, with the floor clips fitted anew to it. The root's rotation is solved with its translation since §12. |

## 11. Roles and stretch (2026-11-18)

An app shows muscles and tendons in roles, several at once and each in its own colour: activated (`drives`, `assists`, `holds`, the three steps the research found defensible) and `stretched`. Which muscles work is the app's input, because a pose does not tell. How far a pose stretches each muscle and tendon, the base computes, so an app gets "stretched" for its own movements without data of its own.

| Topic | Design |
|---|---|
| Roles | A convention, not data: the app paints a structure's palette cell in the colour of its role, like a highlight, and in the normal view its `surface` as well. Suggested colours (`viewer/src/engine/roles.ts`, listed in [INTEGRATION.md](INTEGRATION.md)): one warm hue from strong to light for drives, assists and holds, blue for stretched; a test keeps them apart from each other, from the highlight red and from the muscle grey for full colour vision and both kinds of red-green colour blindness. A structure shows one role, the first of drives, assists, holds, stretched. |
| Attachments | Where a structure lies on bone at rest: its vertices within 3 mm of a bone surface, grouped by the joint that bone follows (the main one of the blended spine), at least 3 a group. The path runs from the two groups furthest apart in the skeleton through the groups between them; groups off that way drop out (the erector spinae lies against the shoulder blade but runs from pelvis to head). On each bone it enters where the structure comes from the bone before and leaves towards the next, so a muscle along a bone keeps its length on it. Exported per point in the frame of its joint (`structures[].attachments`), the left side mirrored from the right. |
| Units | A tendon on bone at one end only runs on in the muscle that ends in it and reaches furthest (the calcaneal tendon in the gastrocnemius, to the femur); the muscles take its bone. A muscle on one bone only continues in a connective structure it touches, to its far end (tensor fasciae latae through the iliotibial tract to the shin). What spans nothing at 3 mm is tried at 6 and 9 mm (sartorius). |
| Not attached | Contact cannot tell lying on a bone from attaching to it where bones glide or crowd. A table in `pipeline/stretch.py` drops such a bone for nine structures: the rib cage under subscapularis and infraspinatus, femur or tibia behind soleus, semimembranosus and the gastrocnemii, the collarbone under serratus anterior, trapezius middle and the infrahyoid muscles. |
| Wrapping | Between two points the path wraps round every joint it crosses once that joint bends away from it: round a sphere at the joint, as far from it as the path passes at rest (at most 0.9 of its points' distance, so that it starts smoothly), on the side it passes. The side turns with half the joint's rotation, like the tissue round it. On the inside of a bend the path is straight, and so it is round a joint that only turns about its own bone (the radius). With straight lines between the points, the triceps grew 2 to 4 % longer with the elbow bent 140° and the wrist flexors shorter with the wrist bent back in the handstand; now 15 to 18 % and 7 %. |
| Stretch | Length of the path posed over its length at rest. The default threshold, `stretch.threshold` = 1.045, lies halfway between the most a structure lengthens in `rest` and `stand` (1.039, supinator of the turned forearm) and the least a known stretch needs (1.050, psoas of the back leg in `deep_lunge`). An app may choose its own threshold or use the ratio as a degree. |
| Runtime | `viewer/src/engine/stretch.ts` computes the ratios from the joints' rotations and the metadata; a test holds it to the pipeline's ratios for every pose (`build/verify/stretch.json`). The viewer's switch Stretched paints them for every pose, clip frame and own pose; `hmr.setRoles` paints the other roles. Only `human-muscle-rig.json` changes: 200 of 206 muscles and 7 of 14 connective structures have a path. |

### What the example poses stretch

Ratios of the structures that stretching guides name for these cases, where an example pose covers one (the mobility routine researched for the app included); every one listed is at or above the threshold, and in a one-sided pose its twin is not. `tests/test_stretch.py` holds them.

| Pose | Stretched |
|---|---|
| `front_split` (right leg forward) | hamstrings of the front leg 1.25 to 1.28; iliacus 1.09, psoas 1.06, sartorius 1.10 of the back leg; rectus abdominis 1.12, the back arching as in cow |
| `pancake` | adductors 1.22 to 1.32, hamstrings 1.30 to 1.47, both sides |
| `deep_lunge` (left leg back) | iliacus 1.08, psoas 1.050, sartorius 1.10 of the back leg |
| `side_bend_left` | external oblique 1.16, internal oblique 1.14, quadratus lumborum 1.052, intercostals 1.053, on the right |
| `arms_overhead` | latissimus dorsi 1.44, long head of triceps 1.29 (child's pose, overhead reach) |
| `half_kneeling_stretch` (left knee down, added with §12) | rectus femoris of the back leg 1.089, with its knee bent 85° |

| Finding | Outcome |
|---|---|
| Erector spinae (reported) | One structure from sacrum to skull, a 71 cm path. The 39° of trunk flexion in `crunch_top` lengthen it 4.4 %, just under the threshold; the thoracolumbar fascia over it (5.8 %) shows. The cat of the mobility routine bends further. A long structure stretches less as a whole than in its most stretched part. |
| Rectus femoris (as expected) | 1.02 to 1.04 in front split and deep lunge, where the back knee is nearly straight: it needs the knee bent, as in the half-kneeling stretch. |
| Biceps, short head (reported) | The source's short head ends before the radius, so its path ends on the humerus and the elbow does not stretch it. |
| Forearm at rest | The rest pose turns the forearm fully out, so turning it in lengthens the supinator: 3.9 % in `stand`, the largest ratio of a neutral pose. Poses not built on `stand` keep the palms forward and the pronators at their shortest. |
| Sizes | Shoulder muscles reach 1.5 to 1.7 with the arms overhead (teres major, the abdominal part of pectoralis major): short paths round the shoulder. A ratio compares a structure with itself, not with others. |
| Open | Paths are lines: a fan-shaped muscle (latissimus, the parts of pectoralis and trapezius) is one line from the far end of its origin. A ball joint twisted by 90° or more can flip the side a path wraps round. No check in `verify.py` yet; unit tests carry the validation. |

## 12. Pivoting on hands and feet (2026-11-18)

A figure on the floor on its hands and feet is held at places a translation cannot all reach: the body has to turn about them. The pose `plank` and the clip `push_up` (3.3 s) show it. Numbers are from `pipeline all`.

| Topic | Design or outcome |
|---|---|
| Turn | Where the least-squares translation of §10 leaves a hold more than 1 µm off its target, the root's rotation is solved with it: Gauss-Newton on a small turn about the root joint, with the translation solved anew for every step, until the holds are met to 1 µm or the step stays under 10⁻¹² rad. In directions no hold fixes (where a figure on the floor faces) each frame keeps the turn of the frame before. The turn is baked into the root's rotation, so the files play as before. A figure whose holds a translation meets keeps that result: every file from before the turn is byte-identical, the chin-up included. |
| Anchors | `flat_palm`: under the middle of the open hand, on the plane that the hand with the fingers of `flat_hand` rests on (heel of the hand, thumb and fingertips touch; the finger rows arch up to 5 mm off it). `ball`: the skin under the joints of the toes, moving with the toes. The hold kinds of §10 suffice: the floor holds them as a plane, a pin keeps them in place. |
| Examples | `plank` holds palms and balls on the floor: 0.0 mm, the figure turned by 1.2° from its written `root`, the arms straight. `push_up` is set down like the plank and from 0.2 s pins hands and balls; down to the elbows at 88°, behind the wrists and 18° off the trunk, the chest 17 cm above the floor, and up again. The bottom is written with the root of the top: the holds turn the straight body by 8.5° about the balls of the feet. Nothing enters the floor by more than 4.2 mm, and the clip ends where it began. `handstand` and `planche` hold both palms on the floor. |
| Pins between keys (found) | Four pinned points over-determine the six degrees of freedom of the root: they are met only while the pose keeps the distance from hands to feet. Two keys that agree on it still drift apart between them, because every joint is interpolated by itself: 22 mm halfway for the first pair of keys tried. Top and bottom are therefore fitted together, at five points between them as well, so that the drift stays small and the palms stay flat with the fingers pointing the same way; hands and balls are at most 1.8 mm off their pins, 0.0 mm at the keys. Contacts exact in every frame need the body to give, an ankle or an arm solved frame by frame; the pipeline does not do that. |
| Wrist (found, fixed) | The wrist's flexion axis, taken across the ends of radius and ulna, lay 20° off square to the forearm (the end of the radius slopes), so extending the hand swung it towards the thumb and rolled the palm against the forearm. With the forearm upright the palm stayed at least 13° off flat within the limits, whatever the twist of the forearm: the plank kept the elbows bent to 154° with the wrist at its limits and the palm 5.4° off flat, and the palms of `handstand` (26°) and `planche` (19.5°) rested on an edge. The axis is now a vector in `rig/joints.yaml`, square to the line from elbow to wrist and to the normal of the palm's plane (`flat_palm`): the transverse axis anatomy gives the wrist, across the carpus in the plane of the palm and square to the forearm. Keeping the oblique axis because a real wrist couples extension with radial deviation would model that coupling wrongly: a turn about a fixed oblique axis rolls the palm against the forearm, which a wrist does not do, while the coupling is a path through both rotations that a pose can take with `deviation`. Bent back 94° the palm now lies square to the forearm; the rest pose holds the hand 6° towards the palm (the third metacarpal against the forearm). The extension limit is -100 (was -90): a straight handstand balanced over the palm leans the forearms 8° over the fingers. Round the wrist at -100 4.6 % of the triangles distort. The palm is within 1° of flat in `plank`, `handstand` and `planche`, and within 2.5° in every frame of `push_up` (under 1° at its keys, most halfway down and up). `deviation` is unchanged, so the hands of `chin_up_hang` and `chin_up`, which bend the wrist only that way, are exactly as before. Found on the way: the forearm angles out from the upper arm by the carrying angle whatever its twist, where a real one lines up with the arm when it turns palm-down. A flat palm under a straight arm needs the forearm upright seen from the front, so the plank's hands are 10 cm further out than the shoulder joints, about 3 cm outside the shoulders. |
| Depth | With the elbows at 88° the chest stays 17 cm above the floor. Fitted deeper, with the palms flat between the keys and the fingers keeping their direction, the elbows came in to the trunk (10° off it at 16 cm, 83°). |
| Knee, back and flat foot (added 2026-11-18) | Anchors for kneeling, lying and wall movements: `knee`, the front of the patella, which moves with the shin; `heel`, the underside of the heel, which with `ball` holds a foot flat; `toes`; `upper_back` (shoulder blades and the spine above T6) and `back` (pelvis to shoulder blades), regions that rest with whatever part reaches furthest. `knee` and `heel` carry `within` (5 and 4 cm): on a plane the part of their region that close to the point rests there instead of the point; on a point, a line or as a pin the point is held. A fixed point under the heel would leave the back of the heel 26 mm in a wall behind a handstand with the foot at 0° (10 mm with it pointed 45°); a fixed point on the patella would let the shin press up to 7 mm into the floor with the thigh 30° back. |
| Regions take every vertex (found, fixed) | A region resting on a plane took every third vertex. A left structure's vertices mirror its right twin's but sit at other places in the layer, so the two samples did not mirror: a symmetric pose held on both heels and balls missed by up to 1 mm. Regions now take all their vertices. No hold used a region before, so no shipped file changed. |
| Wall | Setup `wall`: a box 1.6 m wide, 2.4 m high and 10 cm thick standing on the floor, its face at z = -0.5; a hold names the face `{prop: wall, face: front}`. It ships as `dist/setups/wall.glb` and `.usdz` like the bar; the viewer, the RealityKit check and the setup files check take it without new code. |
| Contact examples | In `rig/motion/poses_contacts.yaml`. `half_kneeling_stretch`: left knee and toes on the floor, right foot flat under an upright shin, the back knee bent 85° and the back thigh 10° behind upright with the pelvis tilted back 10°. Rectus femoris of the back leg 1.089 (its twin 1.017); psoas 1.019 and iliacus 1.032 stay under the threshold, the hip being extended 20° beyond the pelvis (52° in the deep lunge). `wall_sit`: buttocks and shoulder blades on the wall, the small of the back 2 to 3 cm off it, thighs level, shins upright. `glute_bridge`: upper back (at T1) and feet on the floor, shoulders, hips and knees in one line 21.5° above the floor, the neck bent 47° in all so that the head rests on the floor; rectus femoris 1.10 on both sides. Every hold is 0.0 mm off without a turn (the angles with decimals are fitted to that), and nothing enters the floor or the wall by more than 3.0 mm in the check. |
| Toes under a kneeling leg (found) | Tucked under, the toes of a kneeling leg need the foot nearly upright: within the foot's 35° of dorsiflexion and the toes' 80° of extension they stay at least 20° off flat and rest on their tips, and the foot reaches the floor before `ball` does. The half kneel lays the foot down pointed (-40°) on the tops of its toes instead. |
| Fitting (found) | Standing, the heel is 5 mm off the floor: a flat foot under an upright shin takes 1.5° of dorsiflexion. The knee bends about an axis that is not square to the thigh: with the hip bent 90°, an upright shin takes the thigh turned out 6 to 7°. |
| Tensor fasciae latae (fixed 2026-11-19) | It followed only the thigh (`joints: [thigh]`), so its origin on the iliac crest swung 15 to 24 cm off the pelvis with the femur in `front_split`, `deep_lunge`, `half_kneeling_stretch`, `wall_sit`, `pancake` and `side_split` and stood out behind the hip, in the wall sit 9.2 mm into the wall (the props check on every vertex). Now it is handed from pelvis to thigh by its place along its length (`along: [0.2, 0.6]`, §4.2): the pelvis alone up to 0.2 of the way from the origin, then the thigh's share growing evenly to 0.6 at the end of the belly, through the in-between joints; it is not evened out with its neighbours, nor they with it. The origin stays on the pelvis in every pose, and in flexion the belly shortens in front of and beside the hip (to 0.64 of its length in the front split, 0.57 in the side split) instead of passing behind it; it keeps 0.56 of its volume at worst (side split, pancake), and nothing enters the wall. Before and after: poses distorted 1.07 / 1.02 %, flipped 1.07 / 1.04 %, worst volume 0.41 (pectineus) both; facing points crossing 2.04 / 2.03 % (pancake); body into props or floor 9.2 / 5.9 mm (push-up into the floor); clips unchanged. Beside a ball joint the belly would have to shorten by most of its length to follow the femur fully, and its volume goes with its length: the hand-over the research suggests (pelvis to 0.2, smoothstep to the thigh alone at 0.7) leaves it 0.07 in the side split; even all the way to the thigh alone 0.37, with 2.08 % crossings against the iliotibial tract; an end at 0.8 0.43 and 2.07 to 2.10 %; by the angle seen from the hip centre 0.04 to 0.21 in the pancake; evened out with its neighbours, or held while they are, 0.27 to 0.45 and 2.05 to 2.09 %. An end that lags the femur fits the iliotibial tract, which goes slack and slides forward in flexion. |
| Handstand push-up (added 2026-11-18) | The clip `handstand_push_up` (4.2 s, a loop): freestanding, held by nothing but pins on both flat palms from its first frame; 0.4 s at the top, 2 s down, 0.3 s at the bottom, 1.5 s up. Its angles come from coaching sources (CrossFit, StrongFirst, hand-balancing tutorials) and a side-view photo of the bottom; no study measures the press. The fingers point to the side the back faces and the forearms are turned palm-down (-160 at the top, -147 at the bottom), as in a real handstand and in `handstand`, so the head goes down ahead of the fingertips and the elbows back over the heels of the hands. Top: the shoulders 5 cm ahead of the middle of the palms, the arms 10° off upright, the body leaning 4° with the feet over to the chest side. Bottom: the head 1 cm above the floor and 20 cm ahead of the palms, the elbows bent 90° (76 written: the rest pose holds the elbow 14° bent) and kept in, the forearms 11° off upright with the elbows behind the wrists, the upper arms about level, 81° between upper arm and trunk, the trunk leaning 20° and the legs 24° (hips bent 9°), so that they balance head and shoulders. Nothing but the keys keeps the weight over the hands, so both were fitted together with five frames between them: the centre of mass of the posed body (filled on a 6 mm lattice, uniform density) stays within 1.8 cm of the middle of the palms in every frame, towards the fingertips on the way, the palms within 1° of flat and 37.8 to 38.3 cm apart (pins at most 1.5 mm off), the fingers within 4.3° of one direction. Nothing enters the floor and the clip ends where it began. The top is its worst frame: 0.70 % of the triangles flip and 1.49 % of the facing points cross (ribs through intercostals, as everywhere); the bottom flips 0.23 %, pronator teres keeps 0.63 of its volume, the upper arm reaches 13 mm into the trunk. Limits: the elbows stay within 4° of straight back and inside the hands (forearms 7° in seen from the front), where the sources have them about 45° out; a flat palm lets the forearm lean only towards the fingers, as a real wrist does, so elbows out need the hands turned out with them, and with the fingers 20° out (instead of 7°) the bottom took the radial deviation to its limit and brought the elbows only 6° out. The shoulders open to 161° at the top (156° between upper arm and trunk), where the sources ask for 170 to 180: the lean the owner asked for puts them ahead of the hands, and with the arms at 170° the top flips 0.76 %, near the clip limit. There is no key halfway, because every key stops the motion (ease in and out). Verification shots: top, halfway and bottom seen from the side, a little from the chest where the triceps face, and the bottom from behind in x-ray, because from there the trunk hides the triceps. |
| Open | Contacts that hold exactly between keys (the body giving, as above), toes that tuck under a kneeling leg, a forearm that lines up with the arm when it turns palm-down. Elbows turned out over flat palms, which takes the hands turned out further. |

## 13. Lighter model and show-through patches (proposal, 2026-11-19)

The concrete design for D5 and for patches on both models. "Measured" means a prototype on the current build (`22d0117`) with the pipeline's own modules; the scripts and renders are in `.cache/agents/2.1-lite-design/` (not tracked). Everything else is an estimate. Besides D5, three requirements from the owner: no surface that is never seen, but never a hole; a highlighted structure or one with a role shows its colour wherever it is seen, also in poses no one tested; "never seen" is judged over the whole range of motion, not only over the examples.

### 13.1 Recipe: one closed surface instead of culled meshes and a core

The research plan (`.cache/research/phone-budget.md` §4) keeps the full model's meshes, removes the faces no pose shows, decimates the rest and puts a body core behind it. A simpler surface meets the owner's requirements by construction: the outer boundary of the body's solid, every face carrying the cell of the structure beneath it. The whole surface is the "core with cells": a spot that a pose opens shows the structure in front, never a plain core colour.

| | Cull the full meshes, core behind (research) | One closed surface over the body (proposed) |
|---|---|---|
| What remains | the seen faces of the kept structures plus a margin, and a closed core carrying the cells of what was culled in front of it | the boundary of the solid; nothing removed but its inside, which no pose shows |
| Triangles (measured) | 43,747 seen faces of kept structures at today's density (45 mm² per triangle), 68,591 with one ring of margin, plus the core; 41k needs half the density | 40,234 at 51 mm² per triangle, close to today's density everywhere |
| Untested poses | whatever was culled is shown by the core, itself a closed surface with cells | the same surface; the range sweep is a test, not an input |
| Look | creases between muscles kept where faces remain | the line between structures is the baked line of the full model (renders `rest_41k.png`, `cells_41k.png`); grooves remain where the solid has them |

How much of the full model is ever seen (measured): 130,418 soft-tissue triangles, bones ignored as occluders as in the research; a triangle is seen when one of 9 rays from it (its normal, 4 at 35°, 4 at 65°) leaves the posed figure.

| Poses | Seen | Of the research's kept structures |
|---|---|---|
| rest | 39,103 (30.0 %) | 32,533 |
| examples: 31 poses and every second of 564 clip frames | 53,547 (41.1 %) | 40,485 |
| range of motion: 126 single rotations (both limits and halfway, both sides at once), 46 combined sweeps (hip with spine and knee, shoulder with shoulder blade and elbow, forearm, wrist with fingers, ankle with toes, neck with spine, trunk twist and side bend) | 58,006 (44.5 %) | 42,705 |
| both | 59,917 (45.9 %); 100,877 with one ring | 43,747; 68,591 with one ring |

Judging over the range of motion instead of the examples costs 6,370 triangles (+12 %), most in the intercostals, lower back, deep core, abs and hip flexors; 1,911 are seen only in the examples (holds and props that the sweeps do not combine).

### 13.2 Contract

| Topic | Design |
|---|---|
| Files | `human-muscle-rig.lite.glb`, `human-muscle-rig.lite.meshopt.glb`, `human-muscle-rig.lite.usdz` beside the full files. `palette.png`, `setups/` and `NOTICE.md` serve both. `clips/<clip>.usdz` serve both: they carry the skeleton only, which is the same (the RealityKit check plays them on the lighter figure). The lighter files embed the same clips as the full ones. |
| Metadata | One `human-muscle-rig.json`: joints, clips, poses, groups and cells are shared. New `variants.lite`: its `files`, `layers` (one, `body`, index 0, prim `/Figure/Rig/Body`, its triangle count), `modes: ["normal"]`, `doubleSided: true`. Top-level `files` and `layers` stay the full model's. |
| Per structure | `variants`: where it has surface of its own, `["full", "lite"]`; deep muscles that never reach the lighter surface `["full"]`; the new hands and feet `["lite"]`. What a structure shows through the surface of others is in `patches`; a structure in neither shows nothing on that variant. `triangles` stays the full model's count. |
| Patches | `patches[]`: `{cell, covering, deep: [ids], variants}`, ids with their side. One cell per covering structure and deep entry: on one spot of the lower abdomen the external oblique covers the iliopsoas, so that cell belongs to both. |
| Patch colour | In the normal view, on both models, a patch cell takes the first that applies: the highlight of its covering or a deep structure; the strongest role among them (drives, assists, holds, stretched: "the stronger role wins"); otherwise the covering structure's own paint, colour and alpha. In isolate and x-ray (full model only) it copies the covering cell: the deep structure shows itself there. `surface` (§11) stays as it is. |
| Defaults | A patch cell lies in the cell range of its covering structure's layer, so an app that ignores `patches` paints it in that layer's default colour and the figure looks as before. Its highlights do not: a highlighted covering structure leaves its patch spots grey. Updating apps adopt the rule; INTEGRATION says so under Versions. |
| Lighter modes | Normal only. Alpha would cut holes into a closed surface with nothing behind it, so neither isolate nor x-ray exists there; an app that wants focus paints the other cells lighter. The material is double-sided (glTF `doubleSided`, USD `doubleSided`; an app that replaces the material in RealityKit sets its `faceCulling` to none, documented, not yet run), so a fold in a deep bend shows its own colour instead of a gap (§13.6). |
| Versions | Minor: new files, fields and cells. On the full model, patches move faces from a covering structure's cell to its patch cells (Defaults above). |

### 13.3 Catalog

- **No keep, merge or drop decision.** Every structure keeps its cell wherever it lies on the surface; merging is what one surface does anyway, and a structure under others drops out by itself. The research's drop list cost triangles, here it costs nothing: the iliotibial tract, linea alba and superficial bone (shin, kneecap, collarbone, breastbone) keep their colours as on the full model.
- **`catalog/patches.yaml`** (append-only like the cells): an ordered list of entries `{deep: [iliacus, psoas_major], depth_mm: 90, variants: [full, lite], covering: [{structure: external_oblique, cell: 334}, ...]}`; the right side takes `cell`, the left `cell + 1`; a covering may name its own `variants` within the entry's. Order decides where two entries reach the same face: the first wins. A pair the pipeline finds but the file does not list is not drawn; `patches.unlisted` names it, so it can be added with its cell. Cells are written down, never computed, so a mesh fix cannot renumber them.
- **`catalog/structures.yaml`**: `hand` (485) and `foot` (487), layer `shell`, paired, with a new field `variants: [lite]` (default: both). 481 to 484 stay unused.
- **Cell budget (the real limit):** free are 334–383 in the muscles range (50 cells, 25 pairs a side), 398–479 in the connective range (82), 489–495 in the shell range. The research's 26 deep structures found 61 pairs with at least 20 faces a side on either model (measured): 106 cells over muscles, twice what is free. So the list is curated, and muscles that lie and train together share an entry. First list (built, in the file's order), 22 pairs over muscles (cells 334–377) and 3 over connective tissue (398–403); free after it: 378–383 and 404–479:

| Entry (deep) | Depth | Covering (right cell) |
|---|---|---|
| iliacus, psoas major | 90 mm | external oblique 334, sartorius 336, rectus femoris 338 |
| vastus intermedius | 40 mm | rectus femoris 340, vastus lateralis 342, vastus medialis 344, iliotibial tract 398 |
| gluteus minimus | 40 mm | gluteus medius 346, gluteus maximus 348 (lighter model only), iliotibial tract 400 |
| piriformis, deep hip rotators | 60 mm | gluteus maximus 350 |
| adductor brevis | 40 mm | adductor longus 352, pectineus 354 |
| rhomboids | 40 mm | trapezius middle 356, trapezius lower 358 |
| supraspinatus | 40 mm | trapezius middle 360, trapezius lower 362 |
| pectoralis minor | 40 mm | pectoralis major sternocostal 364 and clavicular 366 |
| internal oblique, transversus abdominis | 40 mm | external oblique 368 |
| splenius, semispinalis capitis | 40 mm | trapezius upper 370 |
| erector spinae, deep spinal muscles | 40 mm | latissimus dorsi 372, trapezius lower 374, trapezius upper 376, thoracolumbar fascia 402 |

The depths other than the iliopsoas's are first values: at 40 mm the piriformis reached no face under the thick gluteus maximus, hence 60 mm there. Order (measured): entries reach the same faces in three places, the iliopsoas and the internal oblique on the external oblique (270 faces, the iliopsoas first as decided), the erector spinae and the rhomboids on the trapezius lower (250) and the erector spinae and the splenius on the trapezius upper (110). The rhomboids and the splenius lie on the erector spinae, so it comes last and each face shows the nearer muscle. The gluteus maximus reaches the gluteus minimus on no face of the full model, also at 60 mm, so that covering is the lighter model's only.

Left out: subscapularis (it lies against the ribs, so from outside it would show through the deltoid off its place), the deep forearm muscles (their groups light up through the superficial ones), coracobrachialis, scalenes and levator scapulae (on the surface anyway), quadratus lumborum (under the erector spinae), popliteus.

### 13.4 Geometry of the lighter model

Built in `pipeline/lite.py` (2026-11-19): `lite.build()` returns a `model.Model` with one layer, `body`, cached in `build/lite.pkl`; not yet in `pipeline all` (E1). `uv run python -m pipeline.lite [folder]` builds it and writes renders beside the full model and its deformation in every pose and clip frame. Measured on the 74-joint rig; renders in `.cache/agents/2.2-L1/` (not tracked). The owner's rule for it (2026-11-19): everything at the level of the muscles, nothing laid over them, so hands, feet, head and the fat over muscles add no volume.

| Step | Recipe | Measured |
|---|---|---|
| Solid | On the geometry stage's 1.25 mm lattice: every structure's voxels, and the head's solid, which `body.npz` now keeps. Hands and feet are their own structures (bones, hand and foot muscles, tendons: where the nearest bone is one of theirs and the nearest structure of their limb), closed with a ball of 4 mm (the fingers stay apart) and 7.5 mm (the toes join), the radius fading out over 25 mm up forearm and shin, so wrist and ankle meet them flush; the skin's interior is not used (it made a fuller hand lying over the forearm's muscles). The head's outer 15 mm, where it lies on the neck muscles or the base of the skull rather than the jaw, stands out from them by at most 0.3 times its height above the tissue below the head, so neck and head meet flush; on the lighter model only. Crevices between structures narrower than 7 mm are closed: decimated, they fold into notches, and the cell border draws the line. Body cavities: free space more than 25 mm under the skin that sees the skin along at most 10 % of 64 straight lines (on a 5 mm lattice); depth alone also closed the fat over muscles, up to 25 mm thick in the groin and over the lower back. Enclosed holes filled. | 25.3 litres a side, 6.7 of them cavity; hands and feet at the level of the full model's structures (`hand.png`, `foot.png`) |
| Limb contacts | Where tissue of a limb (the weight field's limb of its structure, else of the nearest structure) touches the trunk or the other leg further than `joined` (joints.yaml) from its joint, a 2.5 mm gap is carved, and the legs part at the midline: the surface does not bridge arm and flank or thigh and thigh. | 1,347 and 889 voxels of 2.5 mm |
| Surface | Marching cubes of the distance field (smoothed with sigma 0.8 voxels, in the head 4.5 as the full model's, in hands and feet 1.4, faded into each other), the right half mirrored, the largest piece. A lattice value right on the surface would put vertices that the welding merges into a non-manifold edge: such values are moved by 1/100 voxel. | 3.25 M triangles, 1.78 m², closed 2-manifold |
| Density | Blender's quadric decimation with its symmetry option, in two passes: the rest to 33,600 triangles, then hands and feet to 4,400 of their own (in one pass the thin fingers gave theirs to the rest: 720 a hand). Then a fin (a face and its reverse) is dropped and the right half is mirrored, which makes the sides exact. Where decimation folds a narrow groove into a notch (two faces turned more than a right angle against each other), the vertices round it are relaxed towards their neighbours, up to 6 rounds, not on hands and feet. | 38,012 triangles, 18,948 vertices; head 1,000, hands 1,273 each with five separate fingers, feet 1,655 each, closed; folds 1,161, 543 after relaxing (finger tips, carved gaps) |
| Cells | Each face takes the first structure along its inward normal within 8 mm of its centre, else further in, else that of the nearest face; two rounds of a majority filter over edge neighbours smooth the borders; regions under 6 faces take the structure most common around them. Hands and feet take their own cells, the ends of radius and ulna at the wrist too (they were bone-coloured specks); the ankle keeps its bone colour as on the full model. | 201 cells in 306 regions; faces on bone 2,156, on connective tissue 3,220 |
| Split | Vertices on a cell border are duplicated: position, normal, weights and shade shared, only `u` differs. A left cell's vertices come in the order of their mirror images in the right cell, as `verify.check_symmetry` compares them. | 24,393 vertices |
| Shade | Occlusion as the full model's, from the lighter solid. The line between structures from the surface's own cell borders, darkening the vertices within 4 mm of one as the full model darkens its rims: the lattice's border field mottled thin sheets (trapezius) with the borders just beneath them. Outlines are jagged at the triangle size, as the patches' are. | `rest.png`: the back without mottling |
| Primitive | One, `Body`; one opaque, double-sided material. | GLB 2.52 MB, meshopt GLB 0.54 MB with the clips, by today's writers (32-bit indices; USD needs E1) |

### 13.5 Patches on both models

Built in `pipeline/patches.py` (2026-11-19), not yet wired into the build (E1). Renders: `.cache/agents/2.2-P1/` (not tracked).

| Topic | Design or outcome |
|---|---|
| Region | A covering face shows an entry's deep structures when a ray along its smoothed inward normal (vertex normals averaged over 4 rings of neighbours, about 1–2 cm; vertices merged by position, so the lighter model's cell borders do not stop it) reaches one of them within `depth_mm`, sampled every millimetre from 2 mm on the lattice, before any bone. Two rounds of a majority filter over edge neighbours remove specks and pinholes, per entry; a face then takes the first entry in the file that reaches it and lists its structure. On the lighter model every face counts. |
| Full model region | The faces within 2 mm of the free space around the body's solid, taken from the lattice, so the lighter surface is not needed: free voxels joined to the outside, body cavities closed. A cavity is skin interior deeper than 25 mm with no skin in sight, neither on the straight way to the nearest skin nor straight to the front, back, up, down or outward (on a 2.5 mm lattice). Depth alone, the lighter model's rule (§13.4), also closes the fat over muscles where it is thicker than 25 mm (groin, lower trapezius): 2,200 more faces seen at rest are lost, the iliopsoas's groin strip with them. A flood from outside alone counts the inner face of the trunk wall, since the cavities open to the outside at the groin and neck: 78k instead of 45k muscle and connective faces, and four times the unlisted pairs. |
| Cut | Along mesh edges, as the cell split: no new triangles, positions unchanged; a vertex whose faces take two cells gets a copy per extra cell, sharing all but the cell and `u`; unchanged vertices keep their index and the copies follow. Full model: muscles 59,464 → 61,226 vertices, connective 4,526 → 4,854; lighter prototype 27,474 → 28,708. Outlines are jagged at the triangle size, about 1 cm; cutting faces along the outline can come later. |
| Full model | The same list. It shows what x-ray shows, in the normal view, where the deep muscle lies under the surface; where it is seen itself it keeps its own cell. |
| Interface | `patches.apply(model, variant)` cuts the cells into any `model.Model` whose faces carry cells, in place, and returns `[{cell, covering, deep, variants, faces}]` for every listed pair of the variant, ids with their side, faces on that variant. `patches.unlisted(model, variant)` names the pairs found but not listed, from 20 faces a side, before or after `apply`. Both take `lattice=patches.Lattice.load()`, which keeps the exterior: 3 s for it, then 1.3 s on the full model, 0.5 s on the lighter prototype. |
| Iliopsoas (measured) | Full model: 174 faces a side, the band over the lower abdomen (external oblique 141) and a strip in the groin beside its own faces (sartorius 25, rectus femoris 8). The prototype's 640 counted pairs the list leaves out (here thoracolumbar fascia 52 a side, internal oblique 23, tensor fasciae latae 23). Lighter prototype: 244 and 251 a side, from the lower abdomen to the inner thigh. Renders `full_iliopsoas.png`, `lite_iliopsoas.png`. |
| Unlisted (measured) | From 20 faces a side, full model: thoracolumbar fascia over the iliopsoas 52, the head over splenius and semispinalis 33–35, scalenes over the erector spinae 29, deltoid lateral over the supraspinatus 25, internal oblique and tensor fasciae latae over the iliopsoas 23 each, gracilis over the adductor brevis 23. Lighter prototype also: gluteus maximus over the erector spinae 68–75, tensor fasciae latae over the internal oblique 38–48, trapezius middle and sternocleidomastoid over the erector spinae 22–26, deltoid anterior over the pectoralis minor 24. None is drawn; the thoracolumbar fascia shows the erector spinae there instead. |

Faces a side, every listed pair (full model / lighter prototype right and left; the full model's sides are mirror images):

| Entry | Covering: full / lighter |
|---|---|
| iliacus, psoas major | external oblique 141 / 138, 140; sartorius 25 / 80, 86; rectus femoris 8 / 26, 25 |
| vastus intermedius | rectus femoris 322 / 266, 278; vastus lateralis 391 / 160, 169; vastus medialis 27 / 40, 41; iliotibial tract 108 / 209, 212 |
| gluteus minimus | gluteus medius 171 / 40, 44; gluteus maximus (lighter only) – / 28, 24; iliotibial tract 96 / 204, 202 |
| piriformis, deep hip rotators | gluteus maximus 299 / 250, 218 |
| adductor brevis | adductor longus 52 / 50, 48; pectineus 10 / 16, 16 |
| rhomboids | trapezius middle 42 / 34, 32; trapezius lower 141 / 120, 118 |
| supraspinatus | trapezius middle 29 / 31, 33; trapezius lower 36 / 31, 37 |
| pectoralis minor | sternocostal 100 / 82, 81; clavicular 24 / 37, 33 |
| internal oblique, transversus abdominis | external oblique 356 / 216, 222 |
| splenius, semispinalis capitis | trapezius upper 126 / 96, 93 |
| erector spinae, deep spinal muscles | latissimus dorsi 117 / 118, 130; trapezius lower 140 / 158, 168; trapezius upper 37 / 39, 40; thoracolumbar fascia 262 / 284, 289 |
| All | 6,120 faces of 130,418 soft-tissue faces / 5,532 of 40,234 |

### 13.6 Skin weights

| Topic | Design or outcome |
|---|---|
| Method | The full model's chain at the lighter vertices: the weight field sampled in the limb of the structure under each vertex (hands and feet in arm and leg), restricted to its `joints`, twist and in-between joints, `along` where the catalog gives it (measured along the full model's mesh of the structure), evened out over the surface (4 rounds), hinges last, 4 influences. Faces on bone are rigid with their bone part and hold their place while the rest is evened out. The right side is computed and mirrored; a vertex on the midline drops a joint together with its twin, so it stays its own mirror image. Copies at cell borders share the weights. |
| Alternative (measured) | Taking the weights of the nearest 6 vertices of the same structure in the full model deformed the same, within 0.35 percentage points in the ten worst poses: the method is not where the difference to the full model lies. |
| Deformation (measured) | Lighter model against the full model's soft tissue, the shares of triangles distorted (area beyond 0.35–2.8 times) and flipped, at most: authored poses (31) 2.66 % and 1.49 % (`pancake`; full 1.30 and 1.32 %), next `handstand` 1.98 and 0.99 %; every clip frame (564) 1.93 % (`handstand_push_up`, arms overhead; full 0.78 %) and 0.93 % (`chin_up` frame 0; full 0.91 %); the range sweeps of §13.1 (172) 2.67 and 2.65 % (reaching up with the shoulder blades raised; full 1.76 % in a bent forward fold and 2.21 % there). Distortion is twice the full model's, flips about the same: where the full model's separate muscles pass through each other at armpit, groin and shoulder, the one surface stretches over them. In the worst poses and frames it looks clean, smooth webs at armpit and groin, no spikes or tears (`pose_pancake.png`, `pose_handstand.png`, `handstand_push_up_frame_0.png`, `grip_chin_up_top.png`). |
| See-through (measured) | Rays from outside on an 8 mm grid from 14 directions whose first hit is a back face (§13.7), lighter / full model (all layers), all rays and the worst pose or frame: authored poses 0.022 % / 0.015 %, at worst 0.15 % (`planche`) / 0.09 % (`pancake`); every second clip frame 0.040 % / 0.008 %, at worst 0.22 % (`handstand_push_up`) / 0.04 % (`crunch`); range sweeps 0.011 % / 0.010 %, at worst 0.39 % / 0.38 % (an arm raised sideways with the shoulder blade). Drawn double-sided they are folds in their own colour, not holes. Tool: `.cache/agents/2.2-L1/measure.py`. |
| Limits (proposed) | The full model's (clips 1.5 % distorted, 0.8 % flipped; poses 2 % and 1.2 %) count bones and hidden faces, which hardly deform. For the lighter model, from this build with about a quarter in hand: clips 2.5 % distorted and 1.2 % flipped, poses 3.5 % and 2 %; see-through 0.4 % of the rays in any pose or clip frame (full model 0.15 %). Per-structure volume does not apply: a cell is a patch of one surface, not a closed solid. To be set with the owner in E1. |

### 13.7 Exports, checks, viewer

| Topic | Design |
|---|---|
| Pipeline | A stage `pipeline/lite.py` after the model, cached in `build/lite.pkl`; `pipeline/patches.py` cuts patches into both models. `build.run` writes the three lighter files; the GLB writer gets 16-bit indices below 65,536 vertices and the double-sided material; the USD writer the `Body` prim and `doubleSided`. |
| Sizes (measured) | The real exporters on the 40k prototype: GLB 2.52 MB, meshopt GLB 0.58 MB, USDZ 2.22 MB (limits 2.5, 0.6, 2.5); without the clips 1.92 and 0.49 MB. 16-bit indices save 0.24 MB of the GLB (estimate). At 38k triangles with the patch borders: about 2.3, 0.57 and 2.2 MB (estimate); if the meshopt file still exceeds its limit, fewer triangles come first. |
| Existing checks, on the lighter model too | glTF validator; GLB structure; budgets (45k triangles, 1 draw call, 74 joints, 4 influences, the D5 sizes); `usdchecker --arkit`; OpenUSD, Blender, three.js (both GLBs) and RealityKit skinning (one part, joint order, the clip files played on it, `faceCulling`); deformation; limits hold; anchors and props (the full model's placement, the lighter surface against props and floor; the skin hand is fuller than the bony one); left/right symmetry; highlights visible. Not: structures stay apart and limbs out of the trunk, which need separate structures. |
| New checks | Closed 2-manifold. See-through: rays from outside on an 8 mm grid from 14 directions, first hit a back face, in authored poses, clip frames and the range sweeps, on both models, with limits from their first build. Every cell and patch seen: each cell of the lighter model and each listed pair on each of its variants has faces seen in the rest pose or a shot, and pairs found but not listed are named. The lighter follows the full: each vertex's distance to the full model's surface, posed against rest. |
| Viewer | A Full/Lite switch; Lite offers Solid only; `palette.ts` paints patches on both by the rule above, roles as before; the Debug state records the variant; lighter shots are added. Full-model shots change only where they colour a deep structure that has patches. |

### 13.8 Work packages

| Wave | Package | Goal | Owns | Needs | Verified by |
|---|---|---|---|---|---|
| 1 | L1 lighter mesh (Opus) | §13.4 and §13.6: surface, cells, split, shade, weights | `pipeline/lite.py`, `pipeline/geometry.py` (keep solids in `body.npz`), `pipeline/catalog.py` and `catalog/structures.yaml` (hand, foot, `variants`), `tests/test_lite.py` | this section | closed manifold, counts, deformation in authored poses and clips within the pose limits, see-through against the full model, renders |
| 1 | P1 patches (Opus) | §13.5 on any surface with face cells; the first list | `pipeline/patches.py`, `catalog/patches.yaml`, `tests/test_patches.py` | this section | iliopsoas renders on the full model, cells in their ranges, every listed pair found, unlisted pairs named, full model unchanged elsewhere |
| 1 | C1 contract (Sonnet) | §13.2: schema, metadata, the patch rule in both runtimes, integration notes | `schema/metadata.schema.json`, `pipeline/metadata.py`, `viewer/src/engine/palette.ts` and its test, `viewer/src/engine/meta.ts`, `tools/rkcheck/Sources/Palette.swift` and `Contract.swift`, `docs/INTEGRATION.md` | this section | rule tests (highlight, then roles, then covering), schema on a stub, `swift build` |
| 2 | E1 exports and checks (Opus) | wire L1, P1, C1 into the build; files and checks of §13.7 | `pipeline/build.py`, `export_glb.py`, `export_usd.py`, `verify.py`, `fixtures.py`, `render.py`, `rig/shots.yaml`, `tools/rkcheck` except `Palette.swift` and `Contract.swift`, `tests/test_export.py`, `tests/test_verify.py` | L1, P1, C1 | `pipeline all --blender`, pytest, RealityKit check |
| 3 | V1 viewer (Sonnet) | the switch, Solid only on Lite, patches on both | `viewer/src` except `engine/palette.ts` and `engine/meta.ts`, `tools/viewer-*.mjs` | C1, E1 | `pnpm check && pnpm test`, full shots unchanged except patched highlights, lighter shots |
| 3 | D1 docs and release (Sonnet) | outcome section, CHANGELOG, README, minor version | `docs/DESIGN.md`, `CHANGELOG.md`, `README.md`, `VERSION` | E1 | the full verification of `CLAUDE.md` |

Between the wave-1 packages: `lite.build()` returns a `model.Model` with one layer `body` and its instances with their face counts; `patches.apply(model, variant)` cuts the patches and returns them with their faces per variant; `metadata.build` takes both. Each package works against stubs of the others until E1 joins them.

### 13.9 Decided (2026-11-19)

By the owner: one closed surface (§13.1); the lighter model drawn double-sided, with deformation limits of its own set from its first build (§13.6); the iliopsoas patch at 90 mm; superficial bone keeps its bone colour on the lighter model. Taken as proposed: the first patch list (§13.3), hands and feet as smooth forms with separate fingers, and apps that highlight adopting the patch rule with this release (§13.2).
