# Who does what on `feature/muscle-mechanics`

Since 2026-12-29 one side does all of it: the owner of the branch took over what stood here as the work of side B. Before you change anything on this branch, ask.

This page is deleted before the branch is merged. What the branch is about: [muscle-mechanics.md](muscle-mechanics.md).

## What was side B's

| | State |
|---|---|
| Shapes that take half the room in GLB and USDZ | done: a quarter in the GLB, half in the USDZ |
| The viewer's tests on Windows without `unzip` | done |
| The female body | after the male one, on the same computer |
| Frame rate | measured on a PC once the male body is fitted |
| The solver's C code (`pipeline/tissue/kernels.c`) with Clang | done on Windows: the tests pass, and two poses of the knee come out as with GCC, to a millionth of a millimetre. It compiles for a Mac and was not run on one |
| The shapes in RealityKit, and the frame rate on a real phone | open: needs a Mac with Xcode and an iPhone |

Whoever has a Mac can help, and needs nothing but this branch:

- **C code:** `uv run pytest tests/test_native.py tests/test_tissue_fronts.py tests/test_tissue_cells.py tests/test_tissue_touch.py`. Done when they pass, or it is known exactly what fails.
- **RealityKit:** `uv run python -m pipeline all` runs `tools/rkcheck/` on a Mac by itself, which does not look at the shapes yet. [shapes.md](integration/shapes.md) has code for them that was never run. Look at the left limbs first: they share the points and moves of the right ones, and a transform that reflects (`geomBindTransform`) takes them to their side. Done when the figure looks as in the viewer with the elbow and the knee at 120 degrees, and the guide says "verified" with the version of the system.
- **Frame rate:** 95 of 100 frames within 33.3 ms on a real phone, for both bodies and three clips, with the phone's name.

## Milestones

| | What | State |
|---|---|---|
| M0 | the solver brings the deepest bends to their end | done |
| M1 | fit of the male body in git, solver frozen | running |
| M2 | shapes at half the size | done |
| M3 | fit of the female body in git | open, after M1 |
| M4 | both bodies exported, every check passes | open |
| M5 | pull request | open, when the owner asks for it |
