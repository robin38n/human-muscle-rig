# Who does what on `feature/muscle-mechanics`

Two people work on this branch at the same time. This page says who touches which file, so that neither waits for the other or undoes the other's work. It is deleted before the branch is merged.

Written on 2026-12-28. What the branch is about: [muscle-mechanics.md](muscle-mechanics.md).

## The cut

| | Side A: the muscles | Side B: files, apps and devices |
|---|---|---|
| Who | the owner of the branch | you, who join |
| Does | solves how the muscles lie in each pose, and fits skin weights and shapes to it | brings the result to apps: small files, iPhone, frame rate, other machines |
| Hands over | one file for each body in `rig/tissue/` | an export that holds it within the size budgets |

Side B only ever reads what A hands over. So B can work on the exports while A is still computing.

## Whose files

Only the owner of a file changes it. Whoever needs a change on the other side says so, and the other makes it.

| Side A | Side B |
|---|---|
| `pipeline/tissue/` | `pipeline/export_glb.py`, `pipeline/export_usd.py`, `pipeline/pack.py`, `pipeline/metadata.py` |
| `rig/tissue.yaml` and the folder `rig/tissue/` | `pipeline/checks/files.py`, `schema/metadata.schema.json` |
| `pipeline/forms.py`, `pipeline/checks/tissue.py` | `pipeline/runtime.py`, `tools/`, among it `tools/rkcheck/` |
| `pipeline/model.py`, `pipeline/build.py`, `pipeline/pose.py`, `pipeline/ports.py` | `viewer/` |
| `tests/test_tissue_*.py`, `tests/test_forms.py` | the tests of the files above |
| `docs/muscle-mechanics.md`, `docs/adr/62-muscles-from-solved-volumes.md` | `docs/integration/` |

Everything that stands in neither column, such as `README.md`, `CLAUDE.md`, `rig/joints.yaml` or `tests/data/`: ask first.

## What side B does

In this order. The first three can begin at once.

### 1. Shapes that take half the room

The files are too large with the shapes in them. This is what the first trial gave, with six shapes for each arm and leg:

| File | Without shapes | With them | Budget |
|---|---|---|---|
| GLB | 8.39 MB | 10.20 MB | 9.0 MB |
| GLB, meshopt | 1.96 MB | 2.51 MB | 2.1 MB |
| USDZ | | 10.56 MB | 9.0 MB |
| complete GLB | | 12.43 MB | 10.8 MB |
| complete USDZ | | 11.64 MB | 10.1 MB |

The final result has up to ten shapes for each of four regions, so it grows further. In the GLB a point that a shape moves takes 27 bytes: 12 for its move, 12 for its normal, the rest for its number. Ways to look at: moves as 16-bit integers (`KHR_mesh_quantization`), and no normals for the shapes.

- **Needs from A:** the trial fit, a file of 1.4 MB. It is not in git, as it is only a trial: A sends it directly. Put it into the folder `rig/tissue/` and do not commit it.
- **Try it:** `uv run python -m pipeline all --no-runtime`, then `uv run python -m pipeline verify --only budgets,shapes`.
- **Done when:** the shapes take at most half as many bytes, every point of the file read again lies within 0.01 mm of where it lay before, and the glTF validator, `usdchecker` and the viewer accept the files. A budget is raised only by the owner.

### 2. The solver's C code on another machine

`pipeline/tissue/kernels.c` has only been compiled with GCC on a PC. On a Mac nobody has tried it.

- **Try it:** `uv run pytest tests/test_native.py tests/test_tissue_fronts.py tests/test_tissue_cells.py tests/test_tissue_touch.py`
- **Done when:** these tests pass with Clang on a Mac, or A knows exactly what fails. The file belongs to A: send the change, do not push it.

### 3. The viewer's tests on Windows

Three tests of `viewer/src/archives.test.ts` call the program `unzip`, which Windows does not have.

- **Done when:** `pnpm test` passes on Windows without it. A small job to get to know the repository.

### 4. RealityKit

Nobody has seen the shapes in RealityKit yet, as side A has no Mac. [shapes.md](integration/shapes.md) has code for it that was never run.

- **Needs:** a Mac with Xcode, best an iPhone as well, and the trial fit from task 1.
- **Try it:** `uv run python -m pipeline all` runs `tools/rkcheck/` on a Mac by itself. It does not look at the shapes yet.
- **Done when:** the check sets the shapes with the elbow and the knee at 120 degrees, the figure looks as in the viewer, and the guide says "verified" with the version of the system.

### 5. Frame rate on a phone

95 of 100 frames have to be drawn within 33.3 ms, for both bodies and three clips. `node tools/viewer-speed.mjs` measures it on a PC: the squat of the trial took 24.8 ms in the middle and 29.5 for 95 of 100, on a weak graphics chip with the processor slowed four times.

- **Needs from A:** the first real fit (milestone M1).
- **Done when:** the same is measured on a real phone, with its name and the numbers.

### 6. The female body, if B's computer is strong enough

It has as many poses as the male one, some hours of computing. Six cores, 16 GB of memory and GCC or a Clang that passed task 2.

- **Needs from A:** the word that the solver is frozen (milestone M1). Before that every hour is wasted, as a change to the solver makes the poses out of date.
- **Try it:** `uv run python -m pipeline tissue --body female`. A run that was stopped goes on where it was. It is the first time: a region that does not build goes to A.
- **Done when:** its file lies in `rig/tissue/`. This one file B commits.

## What side A does

1. Solve the 107 poses of the male body and judge them. This is running.
2. Fit skin weights and shapes, commit the file of the male body, freeze the solver: **M1**.
3. Build with it and settle what the checks find: feet on the floor, bones that show through, the reference data for ports.
4. The proofs: finer cubes, the way back, three equal runs, times.
5. The female body, unless B takes it.
6. Merge `main` into the branch, write the last text and open the pull request.

## Rules for one branch

- `git pull --rebase` before every push. Small commits, pushed often. Never `--force`.
- Only A merges `main`.
- Nobody formats or renames files of the other side. On Windows check the style with `pnpm exec prettier --end-of-line auto --check viewer tools`.
- No limit of a check is moved so that it passes.
- `uv run python -m pipeline tissue` takes hours and is not needed for the tasks 1 to 5. Without a file in `rig/tissue/` a build makes the model as before, without shapes.
- Commit subjects as in [CONTRIBUTING.md](../CONTRIBUTING.md). There is one pull request for the branch, at the end.

## Milestones

| | What | Who | State |
|---|---|---|---|
| M0 | the solver brings the deepest bends to their end | A | done |
| M1 | fit of the male body in git, solver frozen | A | running, about 2026-12-29 |
| M2 | shapes at half the size | B | open |
| M3 | fit of the female body in git | A or B | open, after M1 |
| M4 | both bodies exported, every check passes, RealityKit and phone measured | A and B | open |
| M5 | pull request | A | open |

Whoever reaches one changes its state here. This table is the one place that both edit.
