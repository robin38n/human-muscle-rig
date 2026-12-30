# human-muscle-rig

A rigged muscle figure built by script from BodyParts3D 4.0, exported as GLB, USDZ and JSON metadata for apps that show exercises. How to run: [README.md](README.md).

## Rules

- The repository is public on GitHub as `human-muscle-rig`. A change goes to `main` directly or through a feature branch and a pull request, depending on the topic; a pull request is opened only when asked for and lands with conventional subjects, rebased or squashed under a conventional title. No release until the owner approves it; the hosted viewer ([Hosting](docs/adr/56-viewer-hosting.md)) is published at a release and when the owner asks.
- Commits: a subject line; a short body when the reason or the numbers aren't visible in the diff; then the Co-Authored-By trailer.
- Scope: the model, the rig, generic exports, a few example poses and clips that show and test the rig, and the moves of `motion/` that the owner chose to show what it can do, with the muscles these use ([ADR 15](docs/adr/15-poses-and-clips-as-data.md)). Exercises, routines, per-exercise muscle data, Swift packages, app UI and device policy belong in the consuming app.
- The repository names only the movements of its examples and of `motion/`: in files and commit messages a case is described by what the body does and by its numbers.
- A pose a user sets within the joint limits is the model's use: fix what a measurement over the range shows to fail broadly; single odd results of dragging in the viewer get no effort.
- Look at renders yourself before showing them to the owner.

## What to write down

For every agent, whoever it works for. CONTRIBUTING.md, loaded at the end of this section, says where each thing goes and what deserves a record or a page.

- Code, tests and configuration come first; a document says only what they cannot. Add none that has to be kept up beside the code, and put no value, measurement or list into one that the code already has.
- Before proposing another way, read the titles in [docs/adr/README.md](docs/adr/README.md): what was decided and rejected is there. An accepted record is never edited: a changed decision is a new record that supersedes the old one, in the form of that page whatever ADR format a skill brings.
- A decision that meets the three conditions below brings its record with it; most changes have none. Pages of `docs/progress/`, `CHANGELOG.md` and `VERSION` are due by the release. A single pull request may do all of it: never ask for one of its own for such chores.
- Fix a problem you find, or tell the person you work for what keeps you from it. Never write it into a document as a known problem or limit: there is no such list.
- The text of a pull request has the reason, what was measured, a picture before and after where one can see the change, and the decision it goes against, if any.

@CONTRIBUTING.md

## Licences

For every agent, whoever it works for. "Using the work of others" in CONTRIBUTING.md says what may come in. Nobody checks it after you: the owner, the contributors and every app that ships the model rely on it.

- Before anything of others comes in, read its licence where the work was published, not in a search result and not from memory, and record it in the same change. What you can't settle for certain stays out: make it, measure it or take another source.
- Write your own code and text. Code that closely follows somebody's counts as theirs, and a credit that it needs stays in the file, as CONTRIBUTING.md shows. A copyright or licence line is never just deleted.
- What comes in under a licence gets a row in [NOTICE.md](NOTICE.md): the authors, the licence, what was modified. The copyright tag of the files names the owner alone.
- A number gets its source in [docs/sources.md](docs/sources.md) in the change that brings it; the paper needs no notice. Numbers are free whatever the licence, but a new one comes from as few papers as possible and from none under NonCommercial, NoDerivatives or ShareAlike terms. A number without a source is a choice of this project and is called that.
- Files, commits and pull requests are public for good: write only what is true and what you checked. Where a reader could ask whether something may be used, say there why it may.
- Put right at once what breaks these rules, and tell the person you work for, also when it is published already.
- Tests hold the files, the credits and the packages of the viewer to this. Their lists of licences grow only when the owner says so.

## Verify

- While working, run the tests of what changed and `uv run python -m pipeline verify --only <checks>`, and `pipeline all --no-runtime` when the models have to be built again; the whole pipeline is for the end. `pipeline all` reuses unchanged stages and skips Blender; `pipeline status` names what is stale.
- Before calling a change done, or once at the end of a batch of changes, run what it can affect: `uv run python -m pipeline all --blender --body both` when `pipeline/`, `rig/`, `catalog/` or `schema/` changed; the tests of what changed (`uv run pytest tests/test_<module>.py`; tests read `build/` and `unreleased/`); `uv run ruff check . && uv run ruff format --check .` when Python changed; `rustfmt --check pipeline/*.rs` when Rust changed; `pnpm check && pnpm test` when the viewer or `tools/` changed. Run the full suite (`uv run python -m pipeline test`) before a release and at the end of an unattended run.
- After a push look at its runs (`gh run list`): GitHub builds and checks the model too, but for RealityKit and Blender's renders ([ADR 4.6](docs/adr/04.6-one-set-of-checks.md)), which replaces none of the above.
- A check limit moves only when it fails what looks right, on a measurement and renders looked at; never to pass.
- Re-record `tests/data/record.json` only on purpose (`uv run python -m pipeline record`), in a commit that says why.
- The graphics card draws Blender's renders on a Mac and, where it is an NVIDIA card, on Windows, and on a Mac the viewer's pictures too; with `PIPELINE_GPU=0` the processor does ([ADR 4.5](docs/adr/04.5-kept-results-and-repeatable-builds.md)): compare only pictures of the viewer that the same one drew.
- Interface-only viewer changes must leave the verification shots pixel-identical.

## Viewer

Minimal and quiet, the figure and its movement first. Two layouts, a desktop window and a phone ([On a phone](docs/adr/49-viewer-on-a-phone.md)): look at both after a change to the interface (`node tools/viewer-ui-shots.mjs`, and with `--phone`). The owner reports flaws by pasting Debug-tab state JSON: save it and render it with `node tools/viewer-state.mjs state.json --ui` before judging.
