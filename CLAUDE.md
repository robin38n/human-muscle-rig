# human-muscle-rig

A rigged muscle figure built by script from BodyParts3D 4.0, exported as GLB, USDZ and JSON metadata for apps that show exercises. How to run: [README.md](README.md).

## Rules

- The repository is public on GitHub as `human-muscle-rig`. A change goes to `main` directly or through a feature branch and a pull request, depending on the topic; a pull request lands with conventional subjects, rebased or squashed under a conventional title. No GitHub Pages and no release until the owner approves them.
- Commits: a subject line; a short body when the reason or the numbers aren't visible in the diff; then the Co-Authored-By trailer.
- Scope: the model, the rig, generic exports and a few example poses and clips that show and test the rig. Exercises, routines, per-exercise muscle data, Swift packages, app UI and device policy belong in the consuming app.
- The repository names only the movements of its examples: in files and commit messages a case is described by what the body does and by its numbers.
- A pose a user sets within the joint limits is the model's use: fix what a measurement over the range shows to fail broadly and record what stays as a known limit; single odd results of dragging in the viewer get no effort.
- Look at renders yourself before showing them to the owner.
- [docs/DESIGN.md](docs/DESIGN.md) holds the current decisions with their reasons and the known limits, rewritten in place: a new decision replaces the entry it changes. What was measured goes in the commit body. CHANGELOG.md is written at release from the commit subjects since the last tag.

## Verify

- Check what is fresh vs stale first: `uv run python -m pipeline status` (supports `--body female` and `--json`; read-only, <1 s).
- Fast inner loop:
  - `uv run python -m pipeline all --no-runtime` reuses unchanged stages, incremental release artifacts (`build/artifacts/`), patched models (`build/patched.pkl`), cached attachments (`build/attachments.pkl`), per-frame ray/stretch caches, and per-check verification caches while skipping headless Chromium / RealityKit.
  - `uv run python -m pipeline verify --only <comma-filters>` runs only matching checks (e.g. `--only balance,anchors` or `--only gltf,usd,budgets`) without clobbering `report.json` or running `record.measure`; `--list` prints every check's cached/stale state; `--no-record` skips `build/verify/values.json`.
  - `uv run python -m pipeline test` runs the whole Python suite across parallel workers on all platforms; `uv run pytest tests/test_<module>.py` runs one file.
- Change-impact quick guide (prefer the smallest command while iterating):
  - Viewer only (`viewer/src/`): `pnpm --dir viewer check && pnpm test` (no Python build needed; unchanged viewer bundles skip `vite build`).
  - Pose / clip / setup (`rig/motion/`): `uv run python -m pipeline all --no-runtime` (only changed clips, postures and stretch frames recompute; female builds reuse cached groups in `build/female/carry-groups/`).
  - Single check (`pipeline/checks/`): `uv run python -m pipeline verify --only <name>` and `uv run pytest tests/test_<module>.py`.
  - Exporter (`pipeline/export_glb.py`, `pipeline/export_usd.py`): `uv run python -m pipeline build` then `uv run python -m pipeline verify --only gltf,glb,usd,budgets`.
- Before calling a change done, run what it can affect: `uv run python -m pipeline all --blender`, and the same with `--body female`, when `pipeline/`, `rig/`, `catalog/` or `schema/` changed; the tests of what changed (`uv run pytest tests/test_<module>.py`; tests read `build/` and `unreleased/`); `uv run ruff check . && uv run ruff format --check .` when Python changed; `pnpm check && pnpm test` when the viewer or `tools/` changed. Run the full suite (`uv run python -m pipeline test`) before a release and at the end of an unattended run.
- A check limit moves only when it fails what looks right, on a measurement and renders looked at; never to pass.
- Re-record `tests/data/record.json` only on purpose (`uv run python -m pipeline record`), in a commit that says why.
- GPU rendering was measured and rejected.
- Interface-only viewer changes must leave the verification shots pixel-identical.

## Viewer

Minimal and quiet, the figure and its movement first. Desktop windows only: phone viewports are not a goal until the viewer is hosted. The owner reports flaws by pasting Debug-tab state JSON: save it and render it with `node tools/viewer-state.mjs state.json --ui` before judging.
