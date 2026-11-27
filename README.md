<p align="center">
  <img src="docs/img/banner.jpg" alt="The figure standing, with the back muscles highlighted, in a push-up with the working muscles coloured by role, in a handstand, in a front split with the stretched muscles in blue, and in x-ray with the bones showing" width="100%">
</p>

<h1 align="center">human-muscle-rig</h1>

<p align="center">
  An open, rigged 3D muscle figure that you pose by setting joint parameters,<br>
  built entirely by script from the BodyParts3D anatomy database.
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code: MIT" src="https://img.shields.io/badge/code-MIT-3d7cc9"></a>
  <a href="LICENSES/CC-BY-4.0.txt"><img alt="Assets: CC BY 4.0" src="https://img.shields.io/badge/assets-CC%20BY%204.0-ef9421"></a>
  <img alt="Status: not released" src="https://img.shields.io/badge/status-not%20released-8a8f98">
  <br>
  <img alt="glTF 2.0" src="https://img.shields.io/badge/glTF-2.0-87c540">
  <img alt="USDZ for RealityKit" src="https://img.shields.io/badge/USDZ-RealityKit-000000?logo=apple&logoColor=white">
  <a href="https://www.python.org"><img alt="Python" src="https://img.shields.io/badge/Python-3776ab?logo=python&logoColor=white"></a>
  <a href="https://www.blender.org"><img alt="Blender" src="https://img.shields.io/badge/Blender-e87d0d?logo=blender&logoColor=white"></a>
  <a href="https://openusd.org"><img alt="OpenUSD" src="https://img.shields.io/badge/OpenUSD-1f2937"></a>
  <a href="https://threejs.org"><img alt="three.js" src="https://img.shields.io/badge/three.js-000000?logo=threedotjs&logoColor=white"></a>
  <a href="https://svelte.dev"><img alt="Svelte" src="https://img.shields.io/badge/Svelte-ff3e00?logo=svelte&logoColor=white"></a>
</p>

## What it is

A grey, stylised écorché figure: real, separately modelled muscles, bones, tendons and fasciae, down to the small muscles of the hands and feet, on a full skeleton rig. You pose it by setting joint parameters, and an app makes its own movements the same way. The model and the rig live here; exercises, routines and movements belong to the app that uses it.

- **Pose by parameters:** set the rotation of each joint within its limits, in the viewer's Joints tab or in a motion file; holds keep hands, feet, knees or back on the floor, a wall or a bar. The same file plays in three.js and RealityKit.
- **Highlight** any muscle or muscle group at runtime by rewriting a few texels of one palette texture; no custom shaders.
- **Activation and stretch:** show muscles and tendons as driving, assisting or holding a movement, or as stretched, each in its own colour. The stretch of any pose is computed.
- **Rig:** joint limits, a shoulder blade that glides on the rib cage, a collarbone that follows it, arms and legs that reach their holds.
- **X-ray** shows chosen structures solid behind a translucent veil of the rest.
- **Two models, three runtimes:** the full model and a lighter one for devices that draw the full one slowly (one closed surface on the same skeleton and palette; deep muscles show through patches of the surface above them). GLB for the web and Android, USDZ for RealityKit, and JSON metadata with structures, groups, joints, poses and clips. Example poses and clips (push-up, handstand push-up, chin-up, splits, …) show what the rig can do.

Status: the full body and the lighter model are built and every export and check passes; nothing is released yet.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Node 22.12+ and [pnpm](https://pnpm.io). The RealityKit check also needs macOS with Xcode; it is skipped elsewhere.

```sh
npm install -g pnpm                 # once; Node 25 and later ship no corepack
uv sync && pnpm install && pnpm exec playwright install chromium
uv run python -m pipeline fetch     # 143 MB of BodyParts3D source data, checksummed; the server is slow
uv run python -m pipeline all       # geometry, build, renders, all checks
pnpm viewer                         # http://localhost:8080
uv run pytest
```

Viewer work: `pnpm check` (formatting, types), `pnpm test` (unit tests), `pnpm viewer:build` (static site in `viewer/dist/`). A state copied from the viewer's Debug tab renders with `node tools/viewer-state.mjs state.json`. In the viewer, `?` on the figure (or the keyboard button in the panel) lists every key.

`pipeline all` writes the release files to `dist/` and review material to `build/`:

| Path | Content |
|---|---|
| `dist/human-muscle-rig.glb`, `.meshopt.glb`, `.usdz`, `.json` | the full model and the metadata of both |
| `dist/human-muscle-rig.lite.glb`, `.lite.meshopt.glb`, `.lite.usdz` | the lighter model |
| `dist/human-muscle-rig.clip.*.usdz`, `.json.deflate` | per clip a small USDZ and its frames as compact data (raw DEFLATE of JSON), for either model |
| `dist/human-muscle-rig.motion.json` | the example poses and clips as motion data |
| `dist/human-muscle-rig.setup.*.glb`, `.usdz` | the equipment of each setup (props as static meshes in the figure's world) |
| `dist/human-muscle-rig.ports.json` | reference data for porting the pose rules to another language |
| `dist/human-muscle-rig.palette.png`, `.NOTICE.md`, `.SHA256SUMS` | the default palette, the attribution to show, the checksums of the others; every file of `dist/` is named after the model, so that a flat app bundle holds them |
| `build/renders/contact/` | every test shot rendered by three.js and RealityKit side by side, and by Blender after a `--blender` run |
| `build/verify/report.json` | results of all checks |

Single stages: `geometry`, `build`, `render`, `verify`; `preview --only <ids>` renders chosen structures on the bones.

Results in `build/` made from unchanged inputs are reused: the geometry, the skin weights and every reference render whose scene did not change. `--fresh` redoes everything. Blender's checks (the reference renders and its glTF import) run only with `--blender`: run `pipeline all --blender` now and then, and before calling a change done. Worker processes use half the cores at low priority; `--jobs N` (or `PIPELINE_JOBS`) changes that. Runs take turns: a second `pipeline` command, also one from a worktree that links the same `.cache`, waits until the first is done.

## Pose it

Set the joint angles in the viewer's Joints tab (`pnpm viewer`), save the pose as a motion file, check it, and play it:

```sh
uv run python -m pipeline motion my-poses.json [--blender]   # bakes and checks it on both models, writes build/motion/my-poses/
```

A motion file is named joint angles, holds and timed keys ([schema](schema/motion.schema.json)). `build/motion/<name>/` holds the baked poses and clips as JSON, and per clip a USDZ and a compact file, which three.js and RealityKit play as they play the examples ([docs/INTEGRATION.md](docs/INTEGRATION.md): Your own poses and clips, Compact clip files). The examples ship as `dist/human-muscle-rig.motion.json`, templates to copy.

## Use the model

[docs/INTEGRATION.md](docs/INTEGRATION.md) describes the files, the palette highlighting, the recipes for three.js and RealityKit, and how to pose the figure and make clips (plain Swift `Codable` types read the motion files). The metadata is the contract ([schema](schema/metadata.schema.json)); releases follow SemVer on it.

## How it is built

- [`catalog/`](catalog) lists every structure: ID, names, group, palette cell and its BodyParts3D source parts.
- [`rig/`](rig) defines joints, their range of motion, the example poses and clips, the equipment they are performed on and the verification shots as text.
- [`pipeline/`](pipeline) turns that into the model: bones are simplified, soft tissue is partitioned on a voxel lattice and re-meshed, muscles missing from the source are generated, skin weights are solved as a field through the body, poses are baked with a few rules of their own (arms hang, the shoulder blade glides on the ribs), and GLB and USDZ are written from one model.
- [`tools/`](tools) and [`viewer/`](viewer) hold the runtime checks and the web viewer (Svelte and three.js, built with Vite).

### Pipeline

```mermaid
flowchart LR
    bp3d["BodyParts3D"]
    catalog["catalog/"]
    rig["rig/"]
    fetch["fetch"]
    sources[".cache/sources/"]
    geometry["geometry"]
    meshes["build/meshes.npz"]
    build["build"]
    model["build/model.pkl"]
    dist["dist/"]
    fixtures["build/verify/"]
    render["render"]
    runtime["runtime"]
    renders["build/renders/"]
    contact["contact"]
    verify["verify"]
    report["build/verify/report.json"]
    bp3d --> fetch
    fetch --> sources
    sources --> geometry
    catalog --> geometry
    geometry --> meshes
    meshes --> build
    catalog --> build
    rig --> build
    build --> model
    build --> dist
    build --> fixtures
    model --> render
    fixtures --> render
    dist --> runtime
    fixtures --> runtime
    render --> renders
    runtime --> renders
    renders --> contact
    dist --> verify
    renders --> verify
    verify --> report
```

### Renders and checks

```mermaid
flowchart LR
    model["build/model.pkl"]
    glb["dist/*.glb"]
    usdz["dist/*.usdz"]
    fixtures["build/verify/"]
    cycles["Blender Cycles"]
    import["Blender glTF import"]
    three["three.js viewer"]
    chromium["headless Chromium"]
    validator["glTF-Validator"]
    rkcheck["tools/rkcheck"]
    usdchecker["usdchecker"]
    usdskel["UsdSkel bake"]
    numpy["numpy reference"]
    sheet["contact sheet"]
    model --> cycles
    glb --> import
    glb --> three
    three --> chromium
    glb --> validator
    usdz --> rkcheck
    usdz --> usdchecker
    usdz --> usdskel
    fixtures --> cycles
    fixtures --> three
    fixtures --> rkcheck
    three --> numpy
    usdskel --> numpy
    import --> numpy
    cycles --> sheet
    chromium --> sheet
    rkcheck --> sheet
```

Design and decisions: [docs/DESIGN.md](docs/DESIGN.md); the viewer's interface: [viewer/DESIGN.md](viewer/DESIGN.md); changes: [CHANGELOG.md](CHANGELOG.md).

## Licence and attribution

Code is [MIT](LICENSE). The model assets (the generated GLB, USDZ, palette and metadata files, and the images in `docs/img`) are [CC BY 4.0](LICENSES/CC-BY-4.0.txt) and adapted from BodyParts3D. If you ship them or anything made from them, show this credit where your app lists its licences:

> human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/).

The files carry the same text in their metadata. Details, the modifications made and the licence verification record: [NOTICE.md](NOTICE.md) and [docs/sources.md](docs/sources.md).

## References

- **BodyParts3D**, release 4.0, Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive. [doi:10.18908/lsdba.nbdc00837-000](https://doi.org/10.18908/lsdba.nbdc00837-000). The only third-party data in the model.
- Mitsuhashi N, Fujieda K, Tamura T, Kawamoto S, Takagi T, Okubo K. *BodyParts3D: 3D structure database for anatomical concepts.* Nucleic Acids Research 37 (Database issue): D782–D785, 2009. [doi:10.1093/nar/gkn613](https://doi.org/10.1093/nar/gkn613)
- **Terminologia Anatomica**, 2nd edition (FIPAT): the Latin names of the structures.
- Built with [Blender](https://www.blender.org) (`bpy`), [OpenUSD](https://openusd.org) (`usd-core`), NumPy and SciPy for the pipeline; [three.js](https://threejs.org), [Svelte](https://svelte.dev) and [Vite](https://vite.dev) for the viewer; [glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) and [glTF-Transform](https://gltf-transform.dev) for checks and compression.
