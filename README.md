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
  <a href="https://github.com/robin38n/human-muscle-rig/releases/latest"><img alt="Release" src="docs/img/release.svg"></a>
  <a href="https://github.com/robin38n/human-muscle-rig/releases"><img alt="Downloads" src="https://img.shields.io/github/downloads/robin38n/human-muscle-rig/total?label=downloads&color=1f7a8c&cacheSeconds=86400"></a>
</p>

<p align="center">
  <img alt="glTF 2.0" src="https://img.shields.io/badge/glTF-2.0-1f7a8c">
  <img alt="USDZ for RealityKit" src="https://img.shields.io/badge/USDZ-RealityKit-1f7a8c">
  <a href="https://www.python.org"><img alt="Python" src="https://img.shields.io/badge/Python-5c5f9e"></a>
  <a href="https://rust-lang.org"><img alt="Rust" src="https://img.shields.io/badge/Rust-5c5f9e"></a>
  <a href="https://www.blender.org"><img alt="Blender" src="https://img.shields.io/badge/Blender-5c5f9e"></a>
  <a href="https://openusd.org"><img alt="OpenUSD" src="https://img.shields.io/badge/OpenUSD-5c5f9e"></a>
  <a href="https://threejs.org"><img alt="three.js" src="https://img.shields.io/badge/three.js-c75a2a"></a>
  <a href="https://svelte.dev"><img alt="Svelte" src="https://img.shields.io/badge/Svelte-c75a2a"></a>
</p>

328 structures (muscles, bones, tendons and fasciae, eyes) on a skeleton of 122 joints. Bend a joint and they follow; pick a muscle and it lights up. You pose the figure by setting joint angles, and an app makes its movements the same way. Exercises and routines belong to the app that uses the model. The last release, 1.2.0, has 118 joints and does not work out yet how hard the muscles work.

> [!IMPORTANT]
> This is not a medical product. The anatomy is simplified, stretch and muscle work are estimates, and the model can contain errors. Don't use it for diagnosis, treatment or medical advice. It comes without any warranty, as its [licences](#licence-and-attribution) say.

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
| **Activation** | How hard each muscle works in a pose or movement, worked out as physics from the body's weight and from what it touches and carries. An app can also name the muscles itself, by role: driving, assisting, holding. |
| **Poses** | A pose is a set of joint angles within their limits. Holds keep hands, feet, knees or the back on the floor, a wall or a bar. |
| **Stretch** | Which muscles a pose lengthens, and how far, is computed from the pose. |
| **X-ray** | The bones and chosen structures stay solid behind the translucent rest. |

There are a man and a woman, on the same joints and with the same examples. By itself the figure has a smooth head. [The face](docs/integration/face.md) is a file of its own beside it, and each body has [its own files](docs/integration/female-body.md), so that an app loads only what it shows.

Everything comes as GLB (web, Android) and USDZ (RealityKit) with JSON metadata, attached to each [release](https://github.com/robin38n/human-muscle-rig/releases); the steps below build it yourself. There is also a lighter figure for slower devices. It is no longer developed, as the full model is not that large and developing both is redundant work; releases from 2.0.0 on leave it out.

## Run it

It builds on macOS and Windows and needs [uv](https://docs.astral.sh/uv/), [Rust](https://rustup.rs), Node 22.18+ and [pnpm](https://pnpm.io). The RealityKit check also needs macOS with Xcode; it is skipped elsewhere.

```sh
npm install -g pnpm                 # once
uv sync && pnpm install && pnpm exec playwright install chromium
uv run python -m pipeline fetch     # 278 MB of BodyParts3D source data; the server is slow
uv run python -m pipeline all       # geometry, build, renders, checks
uv run python -m pipeline all --body female   # the same for the female body (--body both: side by side)
pnpm viewer                         # http://localhost:8080
uv run pytest
```

`pipeline all` writes the release files to `unreleased/dist/` ([what each file is](docs/INTEGRATION.md#the-files)), the test shots side by side to `build/renders/contact/` and the results of the checks to `build/verify/report.json`, with every value they measure in each example to `build/verify/values.json`, which `uv run pytest` holds to the record in `tests/data/record.json`.

`pnpm viewer` opens the same viewer as [online](#try-it), with every body you have built.

<details>
<summary>More commands</summary>

- Unchanged stages are reused; `--fresh` redoes everything (`all --fresh --body both`: for both bodies, hers from what his has just made). A stage runs again when code it ran, a file it read or what made a model it took changed: an edit of formatting, to a function that ran nowhere or to a constant that nothing it ran uses leaves it (`build/kept/`, [ADR 68](docs/adr/68-models-change-on-purpose.md)). With nothing changed, `all` takes its build, renders and checks as the last run left them and prints that run's results.
- `status` (`--body female`, `--json`) reports which stages and kept results are fresh or stale without modifying files.
- Fast iteration: `all --no-runtime` skips web/RealityKit checks; `verify --only <filters>` runs only matching checks (`--list` shows cached/stale status; `--no-record` skips `build/verify/values.json`).
- Tests in parallel on any platform: `uv run python -m pipeline test` (every file, or those named, several at a time).
- How the muscles of the limbs come to rest as they bend: `uv run python -m pipeline tissue` works it out region by region, for hours, and fits skin weights and shapes to it. A build takes what it left in `rig/tissue/` and needs none of this ([how](docs/muscle-mechanics.md#run-it)).
- Blender's reference renders and its import check run only with `--blender`.
- Single stages: `geometry`, `build`, `render`, `verify`. `preview --only <ids>` renders chosen structures on the bones.
- `dist/` and `dist-female/` hold the last release, the files an app pins by their checksums: a build leaves them alone, and a release moves the files it verified from `unreleased/` there ([ADR 4.4](docs/adr/04.4-a-release-is-a-contract.md)).
- `--body female` works on the female body on any stage ([ADR 43](docs/adr/43-female-body-from-the-male.md)); `motion` carries a file to her first, and `carry` writes the carried file alone.
- `--jobs N` sets the number of workers. A second run waits for the first.
- The work on many numbers runs in Rust (`pipeline/*.rs`), which `rustc` compiles once ([ADR 67](docs/adr/67-numerical-work-is-rust.md)); that of the tissue solver is Python, which Warp compiles for an NVIDIA card or the processor ([ADR 72](docs/adr/72-one-tissue-solver-for-card-and-processor.md)). On Windows such a card solves the tissue, casts the rays and draws Blender's renders where there is one, on a Mac the graphics card draws Blender's renders and the viewer's pictures; `PIPELINE_GPU=0` leaves all of it to the processor.
- A run ends with the wall time, CPU time and peak memory of its steps and checks (those of a second or more; all of them in `build/timing/<stage>.json`).
- `record` makes the last run the record, after a change that moves it on purpose: the values of the checks ([ADR 36](docs/adr/36-limits-follow-what-shows.md)), and what each stage takes in instructions, which a busy computer does not change. The tests refuse a stage that takes more than recorded for the same work ([ADR 65](docs/adr/65-only-the-full-model-is-judged.md)).
- Viewer: `pnpm check`, `pnpm test`; `pnpm viewer:build` builds it with the release in `dist/`, which `node tools/last-release.mjs` fetches; `pnpm viewer:publish` has GitHub put the viewer on `main` online with that release ([Hosting](docs/adr/56-viewer-hosting.md)). In the viewer, `?` on the figure lists what the mouse and every key do.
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

The right arm raised by 120°, the elbow bent by 20°. Write the file by hand or with the sliders of the viewer's Joints tab, then bake and check it:

```sh
uv run python -m pipeline motion my-poses.json   # writes build/motion/my-poses/
```

[`motion/`](motion/) has files to start from: 17 moves and 2 holds, a pull-up and a wall walk among them, which the viewer plays beside the examples. The baked poses and clips play in three.js and RealityKit as the examples do ([schema](schema/motion.schema.json); [Motion files](docs/integration/motion-files.md)).

## Use the model

[docs/INTEGRATION.md](docs/INTEGRATION.md) is the guide, ten minutes to read: the files, the samples for three.js and RealityKit, colours, clips and poses. Its [pages](docs/INTEGRATION.md#the-pages) have the rest, from [motion files](docs/integration/motion-files.md) to [equipment](docs/integration/equipment.md). The metadata is the contract ([schema](schema/metadata.schema.json)); releases follow SemVer on it.

## How it is built

- [`catalog/`](catalog): every structure with its ID, names, group, palette cell and BodyParts3D source parts.
- [`rig/`](rig): the joints and their ranges, the example poses and clips, their equipment, the verification shots, the proportions of the female body.
- [`pipeline/`](pipeline): builds the model from those and checks it.
- [`tools/`](tools), [`viewer/`](viewer): the runtime checks and the web viewer (Svelte, three.js, Vite).

### Pipeline

```mermaid
flowchart LR
    source["BodyParts3D"]
    given["catalog and rig"]
    geometry["geometry"]
    tissue["tissue solver"]
    models["models"]
    build["build"]
    dist["unreleased/dist/"]
    render["render"]
    runtime["runtime"]
    contact["contact"]
    verify["verify"]
    source --> geometry
    given --> geometry
    given --> models
    geometry --> models
    geometry --> tissue
    tissue --> models
    models --> build
    models --> render
    models --> verify
    build --> dist
    dist --> runtime
    dist --> verify
    render --> contact
    render --> verify
    runtime --> contact
    runtime --> verify
```

`pipeline all` runs all of this but the tissue solver. That one takes hours and runs before a release; a build uses what it left in `rig/tissue/` ([how it works](docs/muscle-mechanics.md)).

### Renders and checks

```mermaid
flowchart LR
    models["models"]
    glb["unreleased/dist/*.glb"]
    usdz["unreleased/dist/*.usdz"]
    three["three.js viewer"]
    blender["Blender"]
    validator["glTF-Validator"]
    realitykit["RealityKit"]
    usdchecker["usdchecker"]
    sheet["contact sheet"]
    models --> blender
    glb --> blender
    glb --> three
    glb --> validator
    usdz --> realitykit
    usdz --> usdchecker
    three --> sheet
    blender --> sheet
    realitykit --> sheet
```

Blender draws the reference pictures from the models, and opens the GLB to check that it imports as it should.

Decisions: [docs/adr](docs/adr/README.md); changes: [CHANGELOG.md](CHANGELOG.md), and [in pictures](docs/progress/README.md).

## Taking part

Found a mistake, or is something missing? [Open an issue](https://github.com/robin38n/human-muscle-rig/issues). If you want to change something yourself, [CONTRIBUTING.md](CONTRIBUTING.md) explains how, and the issues marked [help wanted](https://github.com/robin38n/human-muscle-rig/labels/help%20wanted) are a good place to start.

## Licence and attribution

| What | Licence |
|---|---|
| The repository: pipeline, rig definitions, catalog, schemas, viewer, tools, tests and docs | [MIT](LICENSE) |
| The release, every file the pipeline generates (models, clips, setups, palette, metadata, motion and reference data), and the pictures in `docs/img` | [CC BY 4.0](LICENSES/CC-BY-4.0.txt) |
| BodyParts3D releases 4.0 and 3.0: the source meshes the build downloads and the release is adapted from, and the element IDs and concept names in `catalog/structures.yaml` | CC BY 4.0, © The Database Center for Life Science |
| The greatest forces of the muscles and the lengths of their fibres, in `rig/muscles.yaml`, `rig/fibres.yaml` and the metadata, after two published models | CC BY 4.0 and MIT, © in [NOTICE.md](NOTICE.md) |

If you ship the release files or anything made from them, show this credit where your app lists its licences:

> human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/).

The files carry the same text in their metadata. An app that ships the metadata ships the notice with it. Details, the modifications made and the licence verification record: [NOTICE.md](NOTICE.md) and [docs/sources.md](docs/sources.md).

## References

- **BodyParts3D**, releases 4.0 and 3.0, Database Center for Life Science (DBCLS), distributed by the NBDC Life Science Database Archive. [doi:10.18908/lsdba.nbdc00837-000](https://doi.org/10.18908/lsdba.nbdc00837-000). The only third-party geometry in the model. The build uses exactly four files, pinned by checksum. Of release 4.0: the polygon meshes `isa_BP3D_4.0_obj_99.zip` ([doi:10.18908/lsdba.nbdc00837-007](https://doi.org/10.18908/lsdba.nbdc00837-007)) and the table `isa_element_parts.txt`. Of [release 3.0](https://dbarchive.biosciencedbc.jp/data/bodyparts3d/20110915/README_e.html), for six muscles of the trunk that 4.0 lacks: `BodyParts3D_3.0_obj_99.zip` and `parts_list_e.txt`. The checksums are in [docs/sources.md](docs/sources.md).
- Mitsuhashi N, Fujieda K, Tamura T, Kawamoto S, Takagi T, Okubo K. *BodyParts3D: 3D structure database for anatomical concepts.* Nucleic Acids Research 37 (Database issue): D782–D785, 2009. [doi:10.1093/nar/gkn613](https://doi.org/10.1093/nar/gkn613)
- FIPAT. *Terminologia Anatomica.* 2nd ed. FIPAT.library.dal.ca. Federative International Programme for Anatomical Terminology, 2019. The Latin names of the structures.
- Built with [Blender](https://www.blender.org) (`bpy`), [OpenUSD](https://openusd.org) (`usd-core`), NumPy, scikit-image and [Rust](https://rust-lang.org) for the pipeline, and [Warp](https://github.com/NVIDIA/warp) for the tissue solver; [three.js](https://threejs.org), [Svelte](https://svelte.dev) and [Vite](https://vite.dev) for the viewer; [glTF-Validator](https://github.com/KhronosGroup/glTF-Validator) and [glTF-Transform](https://gltf-transform.dev) for checks and compression.
