# human-muscle-rig

An open, stylised, rigged 3D muscle figure with the script pipeline that builds it. It is the base for an app that shows exercises: the model and its functions are here, and the app makes its own exercises, routines and movements with them. Any muscle or muscle group can be highlighted at runtime, bones and tendons show through an x-ray mode, and the same model ships as glTF (web, Android) and USDZ (RealityKit).

![Relaxed stance, highlighted back, deep lunge, handstand, x-ray](docs/img/figure.jpg)

**Status: full body, not released.** 257 highlightable structures on 56 joints: muscles down to the small ones of hand and foot, bones, tendons and fasciae. Six example clips (crunch, side bend, jumping jack, a chin-up on a bar, a push-up and a freestanding handstand push-up) and 24 example poses, up to handstand, planche, the splits and holds on the knee, the back and a wall, show what the rig can do; an app poses and animates the figure itself, and the viewer keeps a pose's holds while it is adjusted. Muscles and tendons show as activated or stretched, with the stretch of any pose computed. Equipment such as the bar and the wall ships as a small GLB and USDZ of its own, which the viewer, the RealityKit check and the reference renders all draw. All exports and checks pass. Testing on a physical phone happens in the app.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Node 22+ and [pnpm](https://pnpm.io). The RealityKit check also needs macOS with Xcode; it is skipped elsewhere.

```sh
uv sync && pnpm install && pnpm exec playwright install chromium
uv run python -m pipeline fetch     # 143 MB of BodyParts3D source data, checksummed; the server is slow
uv run python -m pipeline all       # geometry, build, renders, all checks
pnpm viewer                         # http://localhost:8080
uv run pytest
```

Viewer work: `pnpm check` (formatting, types), `pnpm test` (unit tests), `pnpm viewer:build` (static site in `viewer/dist/`). A state copied from the viewer's Debug tab renders with `node tools/viewer-state.mjs state.json`.

`pipeline all` writes the release files to `dist/` and review material to `build/`:

| Path | Content |
|---|---|
| `dist/human-muscle-rig.glb`, `.meshopt.glb`, `.usdz`, `.json` | the model and its metadata |
| `dist/clips/*.usdz` | one small USDZ per clip |
| `dist/setups/*.glb`, `*.usdz` | the equipment of each setup (props as static meshes in the figure's world) |
| `build/renders/contact/` | every test shot rendered by three.js and RealityKit side by side, and by Blender after a `--blender` run |
| `build/verify/report.json` | results of all checks |

Single stages: `geometry`, `build`, `render`, `verify`; `preview --only <ids>` renders chosen structures on the bones.

Results in `build/` made from unchanged inputs are reused: the geometry, the skin weights and every reference render whose scene did not change. `--fresh` redoes everything. Blender's checks (the reference renders and its glTF import) run only with `--blender`: run `pipeline all --blender` now and then, and before calling a change done. Worker processes use half the cores at low priority; `--jobs N` (or `PIPELINE_JOBS`) changes that. Runs take turns: a second `pipeline` command, also one from a worktree that links the same `.cache`, waits until the first is done.

## Use the model

[docs/INTEGRATION.md](docs/INTEGRATION.md) describes the files, the palette highlighting, the recipes for three.js and RealityKit, and how an app poses the figure and makes its own clips.

## How it is built

- [`catalog/`](catalog) lists every structure: ID, names, group, palette cell and its BodyParts3D source parts.
- [`rig/`](rig) defines joints, their range of motion, the example poses and clips, the equipment they are performed on and the verification shots as text.
- [`pipeline/`](pipeline) turns that into the model: bones are simplified, soft tissue is partitioned on a voxel lattice and re-meshed, muscles missing from the source are generated, skin weights are solved as a field through the body, poses are baked with a few rules of their own (arms hang, the shoulder blade glides on the ribs), and GLB and USDZ are written from one model.
- [`tools/`](tools) and [`viewer/`](viewer) hold the runtime checks and the web viewer (Svelte and three.js, built with Vite).

Design and decisions: [docs/DESIGN.md](docs/DESIGN.md); the viewer's interface: [viewer/DESIGN.md](viewer/DESIGN.md). Licence verification: [docs/sources.md](docs/sources.md).

## Licence

Code: [MIT](LICENSE). Model assets: [CC BY 4.0](LICENSES/CC-BY-4.0.txt), adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International. The credit to show in your app is in [NOTICE.md](NOTICE.md).
