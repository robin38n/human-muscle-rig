# human-muscle-rig — design

Status: **approved 2026-11-12** (decisions in §2); the vertical slice of §7 is built, its outcome is in §8. Nothing is published; git is local only.
Evidence for licence statements is in [sources.md](sources.md). "Verified" below means I ran or read it myself in this session; everything else is marked as documented, reported by a research agent, or untested.

## 1. Proposal in brief

- **What:** a grey, stylised male écorché figure. Real, separately modelled muscles, bones and connective tissue, simplified and rigged entirely by script; head, hands and feet replaced by a smooth featureless shell.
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
| **A (chosen)**: build on 4.0, fill the gaps by script, and ask DBCLS about 3.0 in parallel | Assets unambiguously CC BY 4.0 today. "Abs" are carved from the 4.0 external-oblique sheet, which already carries the six-pack relief; lats and the four deep muscles are generated over the underlying structures. If DBCLS confirms, the six are swapped for the real 3.0 meshes. | Generated lats look plainer than modelled muscle. |
| B: use 3.0 now, relying on the licence page | Complete, self-consistent anatomy immediately. | If DBCLS disagrees: relicense assets as BY-SA or rebase onto 4.0. 3.0 and 4.0 differ everywhere (4.0 is taller, with a moved pelvis and thorax), so mixing is not a simple swap. |
| C: accept ShareAlike (3.0 or Z-Anatomy) | Complete anatomy, less work. | Every adaptation of the model must be BY-SA. Buys nothing A cannot reach. |

The inquiry to DBCLS (draft in sources.md) is still to be sent by the repository owner.

| Decision | Outcome |
|---|---|
| D2 name | `human-muscle-rig` |
| D3 copyright line | Robin Neubauer |
| D4 minimum iOS | iOS 18 for the integration notes; the assets themselves need nothing newer than iOS 15 APIs |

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
| `shell` | head, hands, feet: smooth, no facial detail |

- **Structures** are the highlightable units, each with a stable ID such as `rectus_abdominis_l`. Muscles are merged or split to match training vocabulary: deltoid, trapezius and pectoralis major keep their three parts; erector spinae and small deep groups are merged; face, larynx, eye, pelvic floor and hand/foot intrinsics are dropped.
- **Palette:** 512 cells in a 2048×8 RGBA PNG. U selects the structure. V carries baked ambient occlusion, so muscle separation reads in flat grey without runtime AO and without vertex colours. Alpha per cell hides or ghosts a structure.
- **Modes:** normal (all opaque); isolate (alpha-test hides everything except chosen structures, e.g. iliopsoas on the skeleton); x-ray (chosen structures solid, all other soft tissue as a translucent veil over opaque bones).
- **Symmetry:** the left side is the mirrored right side: meshes, weights and IDs.

### 4.2 Rig and skinning

- About 70 joints: pelvis, 5 spine, 2 neck, head; per side clavicle, scapula, upper arm, forearm, radius (so pronation is anatomically right), hand, fingers, thigh, shin, foot, toes, plus twist joints. Joint centres and axes are computed from the bone meshes and published in the metadata, so apps can pose in anatomical angles.
- Bones stay rigid: each follows one joint. Vertebrae and ribs follow a smooth blend along the spine.
- Twist joints are driven by the pipeline at bake time; their formulas are in the metadata for apps that pose procedurally.
- Soft tissue gets weights from one volumetric field diffused from the bone meshes through the body, restricted per structure to the joints it anatomically spans. One shared field means neighbours move together instead of interpenetrating. Linear blend skinning with 4 influences only, the common denominator of all target runtimes.
- Rest pose: BodyParts3D's anatomical position with the ankles normalised so the feet are flat. Y up, +Z forward, metres, origin on the floor.

### 4.3 Animation

Poses and clips are text files: anatomical joint angles, keyframes, easing. The pipeline bakes them at 30 fps, applies the shoulder rhythm and spine distribution, and places the root so the lowest contact points touch the floor. No mocap in v1: the common libraries are not redistributable (Mixamo) or non-commercial (AMASS); permissive sets can be retargeted later.

Test set: crunch and side bend (slice); then jumping jack, squat, push-up, pull-up; static front split, side split, pancake, deep lunge, handstand, planche, human flag.

### 4.4 Deliverables

Per release `vX.Y.Z`, as GitHub Release assets with `SHA256SUMS`:

| File | Content |
|---|---|
| `human-muscle-rig.glb` | float32 master: mesh, skeleton, one glTF animation per clip, default palette, licence in `asset.copyright` |
| `human-muscle-rig.meshopt.glb` | quantised and meshopt-compressed build for web and Android |
| `human-muscle-rig.usdz` | same mesh and skeleton, all clips on one timeline |
| `clips/<clip>.usdz` | one clip each, played on the main figure |
| `human-muscle-rig.json` | structures (ID, palette cell, layer, side, group, names la/en/de, FMA IDs), groups with aliases for the free-exercise-db and react-native-body-highlighter vocabularies, joints, clip ranges, poses; JSON Schema included |
| `NOTICE.md` | attribution to reproduce in apps |

SemVer on the contract: major for changed IDs, joint names, rest pose or palette layout; minor for additions; patch for mesh and weight fixes.

### 4.5 Pipeline

`fetch → ingest → normalise → gap-fill → simplify → rig → skin → shade → animate → export → verify → render`, one command, headless, cached per stage.

- Pinned: Python 3.13, `bpy` 5.2.4 (Blender 5.2 LTS as a pip module), `usd-core` 26.11, numpy/scipy via `uv.lock`; Node 24 with three.js r187, `gltf-validator`, glTF-Transform 4.5.1 via lockfile; Xcode 27 for the optional RealityKit check.
- Blender does mesh processing and reference renders. It does not export: the GLB writer and the USD writer are ours, which gives byte-reproducible output and one skeleton definition.
- Source data is fetched by URL with SHA-256 and never committed. The archive serves about 45 kB/s per connection and its terms forbid heavy load, so builds cache locally; I propose mirroring the source zip as a release asset when we publish (CC BY allows it).
- Names: Latin and English from curated tables cross-checked against Wikidata (CC0) by FMA ID; German curated, since Wikidata covers under half. Individual Terminologia Anatomica terms are public domain (verified).
- Viewer: static three.js page with no build step, for GitHub Pages: orbit, layer and x-ray toggles, group and muscle highlight, clip playback.

```
catalog/   structures, groups, vocabulary mappings (YAML)
rig/       joints, poses, clips (YAML)
pipeline/  Python package, one module per stage
tools/     RealityKit checker (Swift), validators
viewer/    static web viewer
docs/      design, sources, integration notes
```

### 4.6 Verification

- **Standards:** Khronos glTF-Validator, Apple `usdchecker --arkit`, JSON Schema for metadata.
- **Runtime truth:** RealityKit CLI check (joint names and order, clip ranges, parts) with offscreen renders; viewer screenshots through headless Chromium.
- **Skinning equivalence:** a numpy reference compared against UsdSkel's own bake, Blender's glTF importer and three.js; tolerance 0.5 mm.
- **Deformation per pose:** triangle stretch and inversion, per-muscle volume change, penetration depth against the rest pose, left/right symmetry, floor contact, joint limits.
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
| Procedural lats look wrong | Shown in the slice from several angles; D1 upgrade path to real 3.0 meshes |
| 3.0 licence stays unanswered | Option A does not depend on the answer |
| ~120k triangles not enough for ~150 muscles plus bones | Measured in the slice; the owner accepts more (review of 2026-11-12) |
| Palette behaviour on a physical iPhone (sampler, mipmaps) untested | 4-px cells are exact under bilinear filtering; on-device check in your app before release |
| Hand-authored clips are slow to produce | Text format and baking tool are part of the repo; CC0 mocap retargeting possible later |
| Upstream archive slow or gone | Checksummed cache, mirror as release asset |

## 7. Vertical slice (scope)

Torso and core only: pelvis, spine and ribcage, with the shoulder girdle and upper arm bones as unposed context; the trunk muscles (abdominal wall, back extensors, lats, serratus, pectorals, trapezius); linea alba and thoracolumbar fascia. All six gap muscles are included so you can judge route A. Clips: crunch and side bend. Output: GLB, USDZ, metadata, viewer, every check in §4.6, and contact sheets from all three renderers, followed by a review before the full body.

## 8. Slice outcome (2026-11-12)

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
