<p align="center">
  <a href="https://robin38n.github.io/human-muscle-rig/"><img src="docs/img/banner.jpg" alt="The figure standing; from behind, with the muscles of the back highlighted; in a planche, with the working muscles coloured by role and the stretched ones in blue; in a handstand; in a standing forward fold, with the stretched muscles in blue; and in x-ray, with the deep muscles of the back behind the translucent rest" width="100%"></a>
</p>

<h1 align="center">human-muscle-rig</h1>

<p align="center">
  A realistic human body model, fully riggable,<br>
  built by script from the BodyParts3D anatomy database.
</p>

<p align="center">
  <a href="https://robin38n.github.io/human-muscle-rig/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/open-viewer-dark.svg"><img alt="Open the viewer" src="docs/img/open-viewer.svg"></picture></a>
</p>

<p align="center">
  <a href="LICENSE"><img alt="Code: MIT" src="https://img.shields.io/badge/code-MIT-3d7cc9"></a>
  <a href="LICENSES/CC-BY-4.0.txt"><img alt="Assets: CC BY 4.0" src="https://img.shields.io/badge/assets-CC%20BY%204.0-ef9421"></a>
  <a href="https://github.com/robin38n/human-muscle-rig/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/robin38n/human-muscle-rig?color=8a8f98"></a>
</p>

<p align="center">
  <img alt="glTF 2.0" src="https://img.shields.io/badge/glTF-2.0-1f7a8c">
  <img alt="USDZ for RealityKit" src="https://img.shields.io/badge/USDZ-RealityKit-1f7a8c">
  <a href="https://www.python.org"><img alt="Python" src="https://img.shields.io/badge/Python-5c5f9e"></a>
  <a href="https://www.blender.org"><img alt="Blender" src="https://img.shields.io/badge/Blender-5c5f9e"></a>
  <a href="https://openusd.org"><img alt="OpenUSD" src="https://img.shields.io/badge/OpenUSD-5c5f9e"></a>
  <a href="https://threejs.org"><img alt="three.js" src="https://img.shields.io/badge/three.js-c75a2a"></a>
  <a href="https://svelte.dev"><img alt="Svelte" src="https://img.shields.io/badge/Svelte-c75a2a"></a>
</p>

347 structures (muscles, bones, tendons and fasciae, eyes, and the skin and fat over them) on a skeleton of 128 joints. Bend a joint and they follow; pick a muscle and it lights up. You pose the figure by setting joint angles, and an app makes its movements the same way. Exercises and routines belong to the app that uses the model. The last release, 1.1.1, has 261 structures and 76 joints; skin, fat, the face and the finer shoulder are not in it yet.

## Try it

<p align="center">
  <a href="https://robin38n.github.io/human-muscle-rig/"><picture><source media="(prefers-reduced-motion: no-preference)" type="image/avif" srcset="docs/img/viewer.avif"><img src="docs/img/viewer.jpg" alt="The viewer on a computer, with the muscles in use coloured by role, and on a phone, with a muscle of the thigh highlighted and its name under the figure" width="100%"></picture></a>
</p>

**[robin38n.github.io/human-muscle-rig](https://robin38n.github.io/human-muscle-rig/)** opens the last release in the browser, on a computer or a phone, with nothing to install:

- **Look:** click a muscle, a bone or a tendon to learn its name, or search for one; X-ray and the layers show what lies beneath.
- **Move:** go through the poses and clips, with the muscles they use or stretch in colour.
- **Pose:** drag a joint on the figure, or set its angles.

## What it can do

The figures at the top, from left to right:

| Figure | What it shows |
|---|---|
| **Anatomy** | Each muscle, bone, tendon and fascia is a structure of its own. |
| **Highlight** | Any structure or group changes colour at runtime: repaint its cell of one palette texture. The mesh stays untouched and no shader is needed. |
| **Activation** | The muscles a movement uses, coloured by role: driving, assisting, holding. As a clip plays, each lights up when it works. |
| **Poses** | A pose is a set of joint angles within their limits. Holds keep hands, feet, knees or the back on the floor, a wall or a bar. |
| **Stretch** | Which muscles a pose lengthens, and how far, is computed from the pose. |
| **X-ray** | The bones and chosen structures stay solid behind the translucent rest. |

The full model also carries skin and eleven depots of subcutaneous fat. Their thickness follows published measurements from point to point where the underlying anatomy allows. Apps can show [either layer on request](docs/INTEGRATION.md#skin-and-fat). It has the muscles of face and jaw, eyes and a face; [a head without a face](docs/INTEGRATION.md#a-head-without-a-face) comes with it for apps that want a quieter figure.

The model comes in two versions, the full one and a lighter one for slower devices, as GLB (web, Android) and USDZ (RealityKit) with JSON metadata. The lighter one is no longer developed, as the full model is not that large and developing both is redundant work; releases from 2.0.0 on leave it out. The male and female figures share the same joints and motion examples. The female figure also has a mammary gland in the full model. Each body has [its own files and cover meshes](docs/INTEGRATION.md#the-female-body). The built files are attached to each [release](https://github.com/robin38n/human-muscle-rig/releases). The steps below build them yourself.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Node 22.18+ and [pnpm](https://pnpm.io). The RealityKit check also needs macOS with Xcode; it is skipped elsewhere.

```sh
npm install -g pnpm                 # once
uv sync && pnpm install && pnpm exec playwright install chromium
uv run python -m pipeline fetch     # 278 MB of BodyParts3D source data; the server is slow
uv run python -m pipeline all       # geometry, build, renders, checks
uv run python -m pipeline all --body female   # the same for the female body (--body both: one after the other)
pnpm viewer                         # http://localhost:8080
uv run pytest
```

`pipeline all` writes the release files to `unreleased/dist/` ([what each file is](docs/INTEGRATION.md#the-files)), the test shots side by side to `build/renders/contact/` and the results of the checks to `build/verify/report.json`, with every value they measure in each example to `build/verify/values.json`, which `uv run pytest` holds to the record in `tests/data/record.json`.

`pnpm viewer` opens the same viewer as [online](#try-it), with every body you have built.

<details>
<summary>More commands</summary>

- Unchanged stages are reused; `--fresh` redoes everything (`all --fresh --body both`: for both bodies, hers from what his has just made). A stage runs again when code it ran, a file it read or what made a model it took changed: an edit of comments or formatting, to a function that ran nowhere or to a constant that nothing it ran uses leaves it (`build/kept/`, [ADR 4.5](docs/adr/04.5-pipeline.md)). With nothing changed, `all` takes its build, renders and checks as the last run left them and prints that run's results.
- `status` (`--body female`, `--json`) reports which stages and kept results are fresh or stale without modifying files.
- Fast iteration: `all --no-runtime` skips web/RealityKit checks; `verify --only <filters>` runs only matching checks (`--list` shows cached/stale status; `--no-record` skips `build/verify/values.json`).
- `--no-cover` (with `build`, `all`, `render`, `verify` and `test`) leaves out the skin and the fat, for work on what lies beneath them: making them takes over two thirds of a build. What a release takes has them ([ADR 4.5](docs/adr/04.5-pipeline.md)).
- Tests in parallel on any platform: `uv run python -m pipeline test` (every file, or those named, several at a time).
- Blender's reference renders and its import check run only with `--blender`.
- Single stages: `geometry`, `build`, `render`, `verify`. `preview --only <ids>` renders chosen structures on the bones.
- `dist/` and `dist-female/` hold the last release, the files an app pins by their checksums: a build leaves them alone, and a release moves the files it verified from `unreleased/` there ([ADR 4.4](docs/adr/04.4-deliverables.md)).
- `--body female` works on the female body on any stage ([ADR 43](docs/adr/43-female-body-derived-from-the-male.md)); `motion` carries a file to her first, and `carry` writes the carried file alone.
- `--jobs N` sets the number of workers. A second run waits for the first.
- The longest steps of the checks and of the build run in C code that the machine's compiler (`cc`) makes once, or without one in NumPy and SciPy, which take two to four times as long, with the same results. On Windows an NVIDIA card casts the rays where there is one, on a Mac the graphics card draws Blender's renders and the viewer's pictures; `PIPELINE_GPU=0` leaves both to the processor.
- A run ends with the wall time, CPU time and peak memory of its steps and checks (those of a second or more; all of them in `build/timing/<stage>.json`).
- `record` makes the values of the last run the record, after a change that moves them on purpose ([ADR 36](docs/adr/36-limits-by-what-shows.md)).
- Viewer: `pnpm check`, `pnpm test`; `pnpm viewer:build` builds it with the release in `dist/`, which `node tools/last-release.mjs` fetches; `pnpm viewer:publish` has GitHub put the viewer on `main` online with that release ([Hosting](docs/adr/viewer-hosting.md)). In the viewer, `?` on the figure lists what the mouse and every key do.
- The README's pictures and the repository's social preview (`docs/img/social-preview.jpg`): `pnpm readme:pictures` makes them again from the built model.

</details>

## Pose it

A pose is a few joint angles in a motion file:

```json
{
  "poses": {
    "reach": { "angles": { "upper_arm_r": { "flexion": 120 }, "forearm_r": { "flexion": 20 } } }
  }
}
```

The right arm raised by 120°, the elbow bent by 20°. Write the file by hand or with the sliders of the viewer's Joints tab, then bake and check it on both models:

```sh
uv run python -m pipeline motion my-poses.json   # writes build/motion/my-poses/
```

[`motion/`](motion/) has files to start from: 17 moves and 2 holds, a pull-up and a wall walk among them, which the viewer plays beside the examples, and better forms of most of these. The baked poses and clips play in three.js and RealityKit as the examples do ([schema](schema/motion.schema.json); [docs/INTEGRATION.md](docs/INTEGRATION.md), "Your own poses and clips").

## Use the model

[docs/INTEGRATION.md](docs/INTEGRATION.md) describes the files, the highlighting, the recipes for three.js and RealityKit, and how to pose the figure and make clips. The metadata is the contract ([schema](schema/metadata.schema.json)); releases follow SemVer on it.

## How it is built

- [`catalog/`](catalog): every structure with its ID, names, group, palette cell and BodyParts3D source parts.
- [`rig/`](rig): the joints and their ranges, the example poses and clips, their equipment, the verification shots, the proportions of the female body.
- [`pipeline/`](pipeline): builds the model from those and checks it.
- [`tools/`](tools), [`viewer/`](viewer): the runtime checks and the web viewer (Svelte, three.js, Vite).

### Pipeline

```mermaid
flowchart LR
    source["BodyParts3D"]
    geometry["geometry"]
    build["build"]
    dist["unreleased/dist/"]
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
    glb["unreleased/dist/*.glb"]
    usdz["unreleased/dist/*.usdz"]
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

Design and decisions: [docs/adr/README.md](docs/adr/README.md); the viewer's interface: [docs/adr/README.md](docs/adr/README.md#the-viewer); changes: [CHANGELOG.md](CHANGELOG.md).

## Licence and attribution

| What | Licence |
|---|---|
| The repository: pipeline, rig definitions, catalog, schemas, viewer, tools, tests and docs | [MIT](LICENSE) |
| The release, every file the pipeline generates (models, clips, setups, palette, metadata, motion and reference data), and the pictures in `docs/img` | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |
| BodyParts3D releases 4.0 and 3.0: the source meshes the build downloads and the release is adapted from, and the element IDs and concept names in `catalog/structures.yaml` | CC BY 4.0, © The Database Center for Life Science |

If you ship the release files or anything made from them, show this credit where your app lists its licences:

> human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/).

The files carry the same text in their metadata. Details, the modifications made and the licence verification record: [NOTICE.md](NOTICE.md) and [docs/sources.md](docs/sources.md).

## References

- **BodyParts3D**, releases 4.0 and 3.0, Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive. [doi:10.18908/lsdba.nbdc00837-000](https://doi.org/10.18908/lsdba.nbdc00837-000). The only third-party geometry in the model. The build uses exactly four files, pinned by checksum. Of release 4.0: the polygon meshes `isa_BP3D_4.0_obj_99.zip` ([doi:10.18908/lsdba.nbdc00837-007](https://doi.org/10.18908/lsdba.nbdc00837-007)) and the table `isa_element_parts.txt`. Of [release 3.0](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/README_e.html), for six muscles of the trunk that 4.0 lacks: `BodyParts3D_3.0_obj_99.zip` and `parts_list_e.txt`. The checksums are in [docs/sources.md](docs/sources.md).
- Mitsuhashi N, Fujieda K, Tamura T, Kawamoto S, Takagi T, Okubo K. *BodyParts3D: 3D structure database for anatomical concepts.* Nucleic Acids Research 37 (Database issue): D782–D785, 2009. [doi:10.1093/nar/gkn613](https://doi.org/10.1093/nar/gkn613)
- FIPAT. *Terminologia Anatomica.* 2nd ed. FIPAT.library.dal.ca. Federative International Programme for Anatomical Terminology, 2019. The Latin names of the structures.
- Built with [Blender](https://www.blender.org) (`bpy`), [OpenUSD](https://openusd.org) (`usd-core`), NumPy and SciPy for the pipeline; [three.js](https://threejs.org), [Svelte](https://svelte.dev) and [Vite](https://vite.dev) for the viewer; [glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) and [glTF-Transform](https://gltf-transform.dev) for checks and compression.
