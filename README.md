<p align="center">
  <img src="docs/img/banner.jpg" alt="The figure standing, with the back muscles highlighted, in a push-up with the working muscles coloured by role, in a handstand, in a front split with the stretched muscles in blue, and in x-ray with the bones showing" width="100%">
</p>

<h1 align="center">human-muscle-rig</h1>

<p align="center">
  A rigged 3D muscle figure, posed by joint parameters<br>
  and built by script from the BodyParts3D anatomy database.
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code: MIT" src="https://img.shields.io/badge/code-MIT-3d7cc9"></a>
  <a href="LICENSES/CC-BY-4.0.txt"><img alt="Assets: CC BY 4.0" src="https://img.shields.io/badge/assets-CC%20BY%204.0-ef9421"></a>
  <img alt="Status: not released" src="https://img.shields.io/badge/status-not%20released-8a8f98">
</p>

A realistic human body model, fully riggable: muscles, bones, tendons and fasciae are separate structures on a full skeleton. You pose it by setting joint angles, and an app makes its movements the same way. This repository holds the model and the rig; exercises and routines belong to the app that uses them. Nothing is released yet.

- A pose is a set of joint rotations within their limits, set in the viewer or in a motion file. Holds keep hands, feet, knees or the back on the floor, a wall or a bar.
- The rig has joint limits, a shoulder blade that glides on the rib cage, and arms and legs that reach their holds.
- Any muscle or group is highlighted at runtime by rewriting texels of one palette texture, without custom shaders.
- Muscles and tendons can be coloured by their role in a movement (driving, assisting, holding) or as stretched. The stretch of a pose is computed.
- X-ray shows chosen structures solid behind the translucent rest.
- A lighter model for slower devices shares the skeleton and the palette with the full one.
- Exports: GLB for the web and Android, USDZ for RealityKit, JSON metadata. A few example poses and clips show what the rig does.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Node 22.12+ and [pnpm](https://pnpm.io). The RealityKit check also needs macOS with Xcode; it is skipped elsewhere.

```sh
npm install -g pnpm                 # once
uv sync && pnpm install && pnpm exec playwright install chromium
uv run python -m pipeline fetch     # 143 MB of BodyParts3D source data; the server is slow
uv run python -m pipeline all       # geometry, build, renders, checks
pnpm viewer                         # http://localhost:8080
uv run pytest
```

`pipeline all` writes the release files to `dist/` ([what each file is](docs/INTEGRATION.md#the-files)), the test shots side by side to `build/renders/contact/` and the results of the checks to `build/verify/report.json`.

- Unchanged stages are reused; `--fresh` redoes everything.
- Blender's reference renders and its import check run only with `--blender`.
- Single stages: `geometry`, `build`, `render`, `verify`. `preview --only <ids>` renders chosen structures on the bones.
- `--jobs N` sets the number of workers. A second run waits for the first.
- Viewer: `pnpm check`, `pnpm test`, `pnpm viewer:build`. In the viewer, `?` on the figure lists every key.

## Pose it

Set the joint angles in the viewer's Joints tab, save the pose as a motion file, then bake and check it on both models:

```sh
uv run python -m pipeline motion my-poses.json [--blender]   # writes build/motion/my-poses/
```

A motion file holds named joint angles, holds and timed keys ([schema](schema/motion.schema.json)). The baked poses and clips play in three.js and RealityKit as the examples do, which ship as `dist/human-muscle-rig.motion.json` ([docs/INTEGRATION.md](docs/INTEGRATION.md), "Your own poses and clips").

## Use the model

[docs/INTEGRATION.md](docs/INTEGRATION.md) describes the files, the highlighting, the recipes for three.js and RealityKit, and how to pose the figure and make clips. The metadata is the contract ([schema](schema/metadata.schema.json)); releases follow SemVer on it.

## How it is built

- [`catalog/`](catalog): every structure with its ID, names, group, palette cell and BodyParts3D source parts.
- [`rig/`](rig): the joints and their ranges, the example poses and clips, their equipment, the verification shots.
- [`pipeline/`](pipeline): builds the model from those and checks it.
- [`tools/`](tools), [`viewer/`](viewer): the runtime checks and the web viewer (Svelte, three.js, Vite).

### Pipeline

```mermaid
flowchart LR
    source["BodyParts3D"]
    geometry["geometry"]
    build["build"]
    dist["dist/"]
    render["render"]
    runtime["runtime"]
    contact["contact"]
    verify["verify"]
    source --> geometry
    geometry --> build
    build --> dist
    build --> render
    build --> runtime
    render --> contact
    runtime --> contact
    contact --> verify
```

### Renders and checks

```mermaid
flowchart LR
    glb["dist/*.glb"]
    usdz["dist/*.usdz"]
    three["three.js viewer"]
    blender["Blender"]
    validator["glTF-Validator"]
    realitykit["RealityKit"]
    usdchecker["usdchecker"]
    sheet["contact sheet"]
    glb --> three
    glb --> blender
    glb --> validator
    usdz --> realitykit
    usdz --> usdchecker
    three --> sheet
    blender --> sheet
    realitykit --> sheet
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
