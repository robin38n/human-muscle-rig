# human-muscle-rig

An open, stylised, rigged 3D muscle figure for exercise visualization, with the script pipeline that builds it. Any muscle or muscle group can be highlighted at runtime, bones and tendons show through an x-ray mode, and the same model ships as glTF (web, Android) and USDZ (RealityKit).

![The slice in the web viewer](docs/img/slice.jpg)

**Status: vertical slice.** The trunk is built end to end (58 structures, crunch and side-bend clips, all exports and checks). Limbs, head, hands and feet come next. Nothing is released yet.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Node 22+. The RealityKit check also needs macOS with Xcode; it is skipped elsewhere.

```sh
uv sync && npm ci && npx playwright install chromium
uv run python -m pipeline fetch     # 143 MB of BodyParts3D source data, checksummed; the server is slow
uv run python -m pipeline all       # geometry, build, renders, all checks (about 4 minutes)
npm run viewer                      # http://localhost:8080
uv run pytest
```

`pipeline all` writes the release files to `dist/` and review material to `build/`:

| Path | Content |
|---|---|
| `dist/human-muscle-rig.glb`, `.meshopt.glb`, `.usdz`, `.json` | the model and its metadata |
| `dist/clips/*.usdz` | one small USDZ per clip |
| `build/renders/contact/` | every test shot rendered by Blender, three.js and RealityKit, side by side |
| `build/verify/report.json` | results of all checks |

Single stages: `geometry`, `build`, `render`, `verify`; `preview --only <ids>` renders chosen structures on the bones.

## Use the model

[docs/INTEGRATION.md](docs/INTEGRATION.md) describes the files, the palette highlighting and the recipes for three.js and RealityKit.

## How it is built

- [`catalog/`](catalog) lists every structure: ID, names, group, palette cell and its BodyParts3D source parts.
- [`rig/`](rig) defines joints, poses, clips and the verification shots as text.
- [`pipeline/`](pipeline) turns that into the model: bones are simplified, soft tissue is partitioned on a voxel lattice and re-meshed, muscles missing from the source are generated, skin weights are solved as a field through the body, and GLB and USDZ are written from one model.
- [`tools/`](tools) and [`viewer/`](viewer) hold the runtime checks and the web viewer.

Design and decisions: [docs/DESIGN.md](docs/DESIGN.md). Licence verification: [docs/sources.md](docs/sources.md).

## Licence

Code: [MIT](LICENSE). Model assets: [CC BY 4.0](LICENSES/CC-BY-4.0.txt), adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International. The credit to show in your app is in [NOTICE.md](NOTICE.md).
