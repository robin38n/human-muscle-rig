# human-muscle-rig

A rigged muscle figure built by script from BodyParts3D 4.0, exported as GLB, USDZ and JSON metadata for apps that show exercises. How to run: [README.md](README.md). Decisions, outcomes and open items per area: [docs/DESIGN.md](docs/DESIGN.md); the goal and the open work in order: its §14. Release contract: [docs/INTEGRATION.md](docs/INTEGRATION.md). Licence evidence: [docs/sources.md](docs/sources.md).

## Rules

- The repository is public on GitHub as `human-muscle-rig`: push `main` only. No GitHub Pages and no release until the owner approves them.
- Commits: conventional subject line only (`fix: ...`), then the Co-Authored-By trailer; no description body.
- Scope: the model, the rig and its features, generic exports, a few example poses and clips. Users pose it by setting joint parameters; the examples show and test the rig and are not a catalogue of movements. Exercises, routines, sets/reps, per-exercise muscle data, Swift packages, app UI and device support policy belong in the consuming app, as does testing on physical phones.
- Source data is BodyParts3D 4.0 only; release 3.0 stays out (DESIGN D1).
- Authored poses and every frame of authored clips must be clean. A pose a user sets within the joint limits is the model's use: fix what a measurement over the range shows to fail broadly, in its order, and document what stays as a known limit (DESIGN §14). Single odd results of dragging in the viewer get no effort.
- Look at renders yourself before showing them to the owner.
- Record decisions and findings in DESIGN, user-visible changes in [CHANGELOG.md](CHANGELOG.md).

## Verify

- Iterate with `uv run python -m pipeline all`: it reuses unchanged stages and skips Blender.
- Before calling a change done: `uv run python -m pipeline all --blender`, then `uv run pytest` (tests read `build/` and `dist/`), `uv run ruff check . && uv run ruff format --check .`, and `pnpm check && pnpm test`.
- Never relax a check limit or a test to pass; fix the cause or report it. A limit moves only when it fails what looks right: on a measurement and renders looked at, recorded in DESIGN (§36).
- The examples' measured values are recorded (`tests/data/record.json`): one that got worse fails `tests/test_record.py`. Re-record only on purpose, with `uv run python -m pipeline record`, in a commit that says why.
- Pipeline runs take turns through a lock in `.cache/`; a waiting run should be left to wait. GPU rendering was measured and rejected.
- Interface-only viewer changes must leave the verification shots pixel-identical.

## Viewer

Minimal and quiet: no UI animation, the figure and its movement first; the approved look is the reference ([viewer/DESIGN.md](viewer/DESIGN.md)). Desktop windows only: phone viewports are not a goal until the viewer is hosted. The owner reports flaws by pasting Debug-tab state JSON: save it and render it with `node tools/viewer-state.mjs state.json --ui` before judging.

## Agents and worktrees

- Worktrees go in `.claude/worktrees/`. In each: `ln -s <main checkout>/.cache .cache` (sources, ingest, run lock; never stage it), `cp -R <main checkout>/build .` (reuses caches), `uv sync && pnpm install`. Never `git stash`; stage explicit paths.
- Judgement tasks (design, new method, hard fix) go to Opus at xhigh, up to three at once; research and well-specified work to Sonnet.
- Rules every agent gets: `.cache/agents/briefs/common.md`. Run record: `.cache/agents/main.md`; task state files next to it. Research reports: `.cache/research/` (read only the section a task names). Unversioned measuring tools: `.cache/devtools/` (hard-coded paths: copy and re-point).
