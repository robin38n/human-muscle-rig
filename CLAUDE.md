# human-muscle-rig

A rigged muscle figure built by script from BodyParts3D 4.0, exported as GLB, USDZ and JSON metadata for apps that show exercises. How to run: [README.md](README.md).

## Rules

- The repository is public on GitHub as `human-muscle-rig`. A change goes to `main` directly or through a feature branch and a pull request, depending on the topic; a pull request is opened only when asked for and lands with conventional subjects, rebased or squashed under a conventional title. No release until the owner approves it; the hosted viewer ([Hosting](docs/adr/viewer-hosting.md)) is published at a release and when the owner asks.
- Commits: a subject line; a short body when the reason or the numbers aren't visible in the diff; then the Co-Authored-By trailer.
- Scope: the model, the rig, generic exports, a few example poses and clips that show and test the rig, and the moves of `motion/` that the owner chose to show what it can do ([ADR 15](docs/adr/15-poses-and-clips-as-data.md)). Exercises, routines, per-exercise muscle data, Swift packages, app UI and device policy belong in the consuming app.
- The repository names only the movements of its examples and of `motion/`: in files and commit messages a case is described by what the body does and by its numbers.
- A pose a user sets within the joint limits is the model's use: fix what a measurement over the range shows to fail broadly and record what stays as a known limit; single odd results of dragging in the viewer get no effort.
- Look at renders yourself before showing them to the owner.
- Document what one can see change on the model in [docs/progress/README.md](docs/progress/README.md), together with the change itself: one picture, before and after, the same pose and camera in a row (`node tools/progress-pictures.mjs`, run on the model before the change and after it), saved beside it as `YYYY-MM-topic.jpg`, and an entry at the top with what changed and what was measured. Raw pictures and trials stay out of git, in `.cache/`.
- [docs/adr/README.md](docs/adr/README.md) indexes the current decisions with their reasons and the known limits, one file per topic, rewritten in place: a changed decision rewrites its file and keeps its number, a new one takes the next free number, whatever ADR format a skill brings. What was measured goes in the commit body. CHANGELOG.md is written at release from the commit subjects since the last tag.

## Verify

- While working, run the tests of what changed and `uv run python -m pipeline verify --only <checks>`, and `pipeline all --no-runtime` when the models have to be built again; the whole pipeline is for the end. `pipeline all` reuses unchanged stages and skips Blender; `pipeline status` names what is stale.
- Before calling a change done, or once at the end of a batch of changes, run what it can affect: `uv run python -m pipeline all --blender`, and the same with `--body female`, when `pipeline/`, `rig/`, `catalog/` or `schema/` changed; the tests of what changed (`uv run pytest tests/test_<module>.py`; tests read `build/` and `unreleased/`); `uv run ruff check . && uv run ruff format --check .` when Python changed; `pnpm check && pnpm test` when the viewer or `tools/` changed. Run the full suite (`uv run python -m pipeline test`) before a release and at the end of an unattended run.
- After a push look at its runs (`gh run list`): GitHub checks what needs no built model ([ADR 4.6](docs/adr/04.6-verification.md)), which replaces none of the above.
- A check limit moves only when it fails what looks right, on a measurement and renders looked at; never to pass.
- Re-record `tests/data/record.json` only on purpose (`uv run python -m pipeline record`), in a commit that says why.
- GPU rendering was measured and rejected.
- Interface-only viewer changes must leave the verification shots pixel-identical.

## Viewer

Minimal and quiet, the figure and its movement first. Two layouts, a desktop window and a phone ([On a phone](docs/adr/viewer-phone.md)): look at both after a change to the interface (`node tools/viewer-ui-shots.mjs`, and with `--phone`). The owner reports flaws by pasting Debug-tab state JSON: save it and render it with `node tools/viewer-state.mjs state.json --ui` before judging.
