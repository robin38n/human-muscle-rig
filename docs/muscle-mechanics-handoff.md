# Handoff: the limbs' muscles from solved volumes

## Checkpoint on feature/muscle-realism, 2026-12-31

Start at `3fa009b1` or later on [the fork](https://github.com/simon-fritz/human-muscle-rig/tree/feature/muscle-realism). The owner delegated the two decisions below. The original notes describe the starting point at `2ff79dc`. Keep that branch untouched. This page is temporary. Remove it before the final merge.

- The elbow hinge through the trochlea is in use. The knee axis stays put. The merge at `1426f6ba` includes the upstream surface work through `d55cddb6`. Fetch both repositories before continuing. Upstream through `f30cca56` was still being tested separately. Resolve the motion files, rebuild both bodies and retain the stricter checks. Recheck the meshes, joints and pose keys before reusing a solved position.
- Solver version 33 includes the finer arm grid, contact beside fixed attachments and the pull across a fold with a third side. The last run checked 143 of 556 reference targets successfully, with 409 open. At step zero each body still has two collisions of the humerus with the ribs. The targets are `(20, -20, 15, 0)` and `(50, -20, 60, 0)`. Keep both in the results. At 110° knee flexion and −60° of foot dorsiflexion the male solve still needs a repeatable route to rest. Check the medial triceps tip in deep flexion.
- The separate archive `Rechenstand-33.zip` contains the reference results and initial estimates. Restore its two tissue directories into a clean build of the same revision. For each of `male` and `female`, use `uv run python -m pipeline tissue --body male --region arm --only solve,judge --jobs 1` with the body in question. Run the same command with `--region leg --warm`, then with `--region hip --warm` and `--region shoulder --warm`. The female leg has estimates only. Without the archive, omit `--warm` throughout. Let the solver validate every saved result.
- Complete the fitting, export and proof work below. No final shapes are committed. The original brief, specification and draft patch in the ignored folders were unavailable in the cloud. The speed work here was measured independently. The separate German handoff includes per-pose results, timings and the local paths.
- Fetch before each ordinary push to `simon-fritz:feature/muscle-realism`. Only the final pull request goes to `robin38n/human-muscle-rig`. No merge or release.

## Original handoff

This handoff describes `feature/muscle-mechanics` at `2ff79dc` on 2026-12-29. Remove this page before merging into `main`. See [the current state](muscle-mechanics.md#state) for work since the handoff.

What it is about and how it works: [muscle-mechanics.md](muscle-mechanics.md), [ADR 70](adr/70-muscles-from-solved-volumes.md), and for an app [shapes.md](integration/shapes.md).

## What counts most

The owner of this work asks for two things above all. Neither is traded for the other.

1. **Anatomical accuracy.** The muscles have to look and move as in a real body. Every odd place is seen at once: a pointed corner, a hollow, a muscle that leaves its place. A number about the body (an attachment, a lever arm, the angle of a fibre) comes from a paper or an anatomy that is named beside it. What is assumed is said to be assumed. Nothing is made up.
2. **Speed.** It is of the greatest importance, in both places where it shows:
   - *What is computed here.* 278 poses for each of two bodies are worked out for hours, and every change of a mesh, an attachment, a joint or a number means doing it again. So a solver that is twice as fast is not a comfort: it decides how often the anatomy can be improved. Look for speed all the time, and first.
   - *What an app gets.* At least 30 frames a second on a phone, 95 of 100 within 33.3 ms, files as small as they can be.

Best is a gain that gives the same bytes. One that does not has to show that it is as exact ([limits](#limits)). A gain that was not measured is not reported as one.

## Where it stands

| Part | State |
|---|---|
| Solver, fibres, contact, tissue between muscles (`pipeline/tissue/`, 9,400 lines with the C) | works; 181 tests pass |
| Places at rest with the numbers and meshes of today, male | leg 10 of 73, shoulder 3 of 71, arm 0 of 74, hip 0 of 60 |
| The same, female | none; her meshes are built |
| Fit of weights and shapes (`fit.py`, `forms.py`) | works; none that is final. `rig/tissue/` is empty in git, and a trial is never committed there |
| Export to GLB, packed GLB and USDZ, metadata, schema, viewer | works, tried with fits of earlier numbers |
| Checks of the result (`pipeline/checks/tissue.py`, `files.py`) | in place |
| Proofs and times (`tissue --only prove`, `--only bench`), held-back poses, whole movements | tools in place, not run on a final result |
| `main` | merged up to 963e231. 050b7eb (how hard the muscles work, #18) and 8d841e6 (renders on an NVIDIA card, #19) are not in yet: they conflict in `viewer/src/engine/model.ts` alone and change no mesh and no joint. Commits that do make places invalid: fetch before every long run |

The places are kept in `build/tissue/<region>/`, not in git, each under all that it was worked out from. A run takes up what is still valid.

## Two decisions of the owner that come first

Both change what is worked out, so ask before the long run and not after it.

1. **The axis of the elbow.** The skeleton turns the forearm about the centre of a sphere through the end of the humerus. That end is a spool, and the centre lies 6 mm off its middle (5 in the female body). So the ulna sinks into the humerus as it bends, by 4.1, 6.7 and 7.8 mm at 60, 90 and 120 degrees, and what lies below is pushed out: the corner under the bent elbow. About the middle of the spool it is 0.0, 0.2 and 0.4 mm.
   - Commit `0ed6afc` applied the change on the new branch. The original patch remains available with `git show 2ff79dc:docs/muscle-mechanics-elbow-axis.diff`. In a trial at 90 degrees the tendon of the triceps on the olecranon forms the tip of the elbow again, as in a body.
   - It takes a yes, as the task and ADR 70 say that the skeleton stays as it is. Names, number and limits of the joints stay. The hand of a bent arm comes to lie up to 11 mm elsewhere. With it go the line of ADR 70 (not in `main` yet, so it may still be edited), the female body's moves (`pipeline carry`, `motion/female/skeleton.sha256`) and the record (`pipeline record`). Since #18 on `main` the lines along which the muscles pull run round the joints' axes as well, so their lever arms have to be looked at again.
   - The knee is no such case. Only the lateral half of the joint sinks in, by 8 to 9 mm from 90 degrees on: a shin turns inwards as a knee bends, and the rig leaves that to the pose. Moving the axis opens a gap on the medial side. Leave it.
2. **`feature/smooth-muscle-edges`.** A branch of the same owner that smooths the borders of muscles beside bare bone. It merges without a conflict, and it changes meshes at rest. If it is wanted, it goes in before the long run.

## What to do, in this order

1. Make a branch of your own from this one and leave `feature/muscle-mechanics` as it is. Fetch, merge `main`, ask the owner the two questions above, and show pictures early and often.
2. **Speed first.** Take over the draft described [below](#speed), prove it, and go on from there. Every hour spent here comes back in each later run.
3. Anatomy of the elbow: the places under [weak places](#anatomy).
4. `uv run python -m pipeline tissue --only solve,judge` for the male body, all four regions. Look at the first deep poses of each region before you let the rest go on, and at the judge's table after it.
5. `uv run python -m pipeline tissue --only fit`, then `uv run python -m pipeline all --no-runtime`. Settle the precision of the packed file, look at the figure in the viewer, tell the owner the sizes of the files.
6. The female body the same way (`--body female`).
7. The proofs: `--only prove`, `--only bench`, `--set activation`, the poses and movements that were held back, frame rate with `node tools/viewer-speed.mjs` on a quiet machine, the whole suite, `pipeline all --blender --body both`, the viewer on desktop and phone.
8. Rewrite the state in [muscle-mechanics.md](muscle-mechanics.md), delete this page, and write the final report: implemented, tested automatically, verified numerically, looked at, confirmed on the platform, open. A pull request only when the owner asks for it.

## Speed

### Where the time goes

A pose of the elbow, from 60 to 70 degrees on one thread, 183 s beside other processes and before the last speed-up:

| Part | Share |
|---|---|
| Cholesky factors, all of them | 12 % |
| triangular solves and what goes with them (`half`, `half_at`, `back`, `across`) | 17 % |
| energy and stiffness of the elements (`cells.evaluate`) | 12 % |
| contact: energy, stiffness, the way that is free, the search for what is near | 25 % |
| volumes for `_strays`, a sixteenth of that since 43d5d26 | 7 % |
| assembly | 5 % |
| pull of the tissue between muscles | 5 % |
| the rest: NumPy round it, sheets, pattern, crossings | 17 % |

- The way takes 25 to 70 % of a pose, the rest at its end the remainder. The first loose rest at the end alone took half of a pose of the arm (73 of 162 steps), the strict one 7 %.
- A third of the whole factors and half of the small ones fail, as they are tried with too much of the exact stiffness.
- One whole state asks Windows for 26,000 to 46,000 fresh pages of memory (100 to 190 MB), again at every step.
- 110,000 to 270,000 pairs are looked at for 500 to 750 that press.

### What is ready to be taken over

`build/handoff/patches/neon-step-engine.diff`, a draft of another agent against 9b5abf2: lists of what presses kept from step to step, volumes and tissue in C, sparse triangular solves, the exact stiffness alone where the other is not needed, fewer tries that fail. Measured one after the other on the same quiet machine with `short_pose.py`:

| | 43d5d26 | the draft | off the same place, 95 % of the points and most |
|---|---|---|---|
| elbow 60 to 68 | 73 s, 601 factors | 53 s, 488 factors | 0.002 and 0.011 mm |
| knee 40 to 50 | 62 s, 147 factors | 49 s, 143 factors | 0.003 and 0.017 mm |

So it comes to rest where the code of today does, though not in the same bytes. Its 126 tests pass. Not looked at yet: deep bends, the shoulder, four processes beside each other, and the code itself, which is 1,800 lines.

It and commit 43d5d26 both replace the volumes in `_strays`: keep one of the two. Take it over in pieces, each with its test and its measurement.

### What was tried in vain

The reports in `build/handoff/reports/` have the numbers. In short: fewer or looser places on the way (the end takes longer, and it comes to rest elsewhere), old factors with L-BFGS or Anderson, blending all muscles at the exact stiffness, a softer volume first and the hard one after, the steps of the few nodes that still move left out, a factor for each muscle with the contacts beside it as a Woodbury term, a shorter reach of the contact. A rebuild for the graphics card was put off, as the factor is a small part and the rest is many small loops with branches.

### What nobody has tried

- Most poses begun from a blend of solved neighbours, taken apart where that crosses, instead of walked to. It has to prove that nothing passed through anything.
- Muscles condensed to what bends and what touches, as most of a belly moves almost rigidly.
- Factors in single precision with refinement, and kept over steps. The diagonal spans ten powers of ten, from flesh that gives to tendons and bonds.
- Batches on the graphics card, now that it is known which parts take the time.
- Fewer poses for the same fit: 278 for some 24 shapes a region.

### How to measure

```sh
# the same pose with any copy of the code: seconds, steps, factors and a hash of the bytes that come out
PYTHONPATH=<copy> OPENBLAS_NUM_THREADS=1 PIPELINE_JOBS=1 python build/handoff/tools/short_pose.py build/handoff/states/arm_60.pkl 68,0
PYTHONPATH=<copy> OPENBLAS_NUM_THREADS=1 PIPELINE_JOBS=1 python build/handoff/tools/short_pose.py build/handoff/states/leg_40.pkl 50,0
python build/handoff/tools/bench.py arm     # elbow 60 to 90 degrees, compared with the kept end; also leg, shoulder
```

At 43d5d26: arm 73 s, 601 factors, bytes `3e66dbec5cbc171a`; leg 62 s, 147 factors, bytes `bced5d7631637401`. With other processes beside it the same took 98 and 89 s, so measure what you compare one right after the other. Counts and bytes do not depend on that. `save=` and `against=` tell how far two runs lie apart.

## Anatomy

### What the last changes were for

- **Neighbours draw a point out** (b6b874f): the pull of the tissue between muscles was laid on the nearest place of the other muscle too, and one point was drawn out by 36 mm. Now each surface feels the pressure on itself alone.
- **Fibres everywhere** (b93d353): half of extensor carpi ulnaris and two fifths of the muscles on the shoulder blade had no direction of fibres, so nothing held them against a stretch. The potential now takes the second way of the specification (2.2), an even flow over both ends. Fibres lie 4 to 9 degrees from the way of most muscles, where it was up to 37.
- **The medial head of the triceps** (9b5abf2) holds on the olecranon as well (Barco 2017, Negrao 2020).

Beside what was measured on ten arms at 90 degrees ([Murray 2002](https://doi.org/10.1016/s0021-9290(01)00173-7)), in mm from the axis of the elbow:

| | here | with the axis in the middle of the spool | measured |
|---|---|---|---|
| biceps, long head | 48 | 43 | 47 ± 4 |
| brachialis | 32 | 29 | 26 |
| brachioradialis | 30 | 29 | 77 |

### Weak places

Take these up, and look for more: what is wrong shows in a picture before it shows in a number.

- **Elbow from 90 degrees on.** The medial head of the triceps is crushed to a least J of 0.003 to 0.02 beside the olecranon, and has a crease on its inner side. From behind, anconeus and extensor digitorum end in thin corners. The sharpest points stand 22, 18 and 11 mm further off their neighbours than at rest, partly hidden. The source has the extensors 9 to 20 mm behind the axis of the joint, where a body has them on the epicondyle, so they have to go round the condyle.
- **Shoulder raised to the side at 90 degrees.** Before the new fibres one edge was left crossing and one belly off its volume. Not looked at since. Two poses cannot be begun, as the rig lays the humerus into the ribs: a conflict of the target, told and counted.
- **Fibres that arrive:** 97 % in serratus anterior, 95 in the deep rotators of the hip, 92 in vastus intermedius, more than 99 in all of arm and leg.
- **Hollows** of more than 4 mm where a muscle lay on its neighbour: 116 cm² with the knee at 90 degrees, 77 with the elbow at 60.
- **Not solved:** the quadriceps at the knee (a wall there), regions together, one shape for a pose whatever the tension.

### What was tried in vain

Finer meshes at the joints (twice: the shape comes from the attachments), extensor digitorum fixed to the humerus (it cuts 7 mm through the condyle), the lateral head of the triceps freed below the radial groove (Gray has it on the septum too), flesh let into closing bones.

## Limits

Set before anything was fitted, and never moved to pass. The whole list stands in [muscle-mechanics.md](muscle-mechanics.md#judged-by) and in the brief.

| | Limit | Seen last |
|---|---|---|
| volume of a belly | 2 % | 0.5 % at the elbow at 90, 0.2 % at the knee at 90 |
| J off 1, 99th percentile | 8 % | 5.5 and 4.1 % |
| tetrahedra inside out | 0 | 0, but see the medial head |
| an end off its place | 0.2 mm | 0.06 mm |
| faces that cut, away from closed joints | 0 | 0 |
| exported surface off the solved one, 95th percentile and most | 1 and 3 mm | 0.45 and 1.45 mm where it was fitted, more in some poses that were held back; an earlier fit |
| force, last move | 1e-4, 1e-5 | asked of every place |
| finer cubes, smaller steps, a wider region, the way back, three equal runs | see the page | to be run on the final numbers |
| one region against all of them | a quarter of the time | to be run |
| frames on a phone | 30 a second, 95 % within 33.3 ms | to be measured |

The files, without shapes and with a trial of all four regions, against their budgets: GLB 8.39 and 9.78 of 9.0 MB, packed 1.96 and 4.44 of 2.1, USDZ 8.33 and 14.55 of 9.0. Only the owner raises a budget: bring the numbers and what each choice costs. `SPARE` at 0.3 mm and `ENOUGH` at 0.8 in `fit.py` make them smaller.

## Rules that hold

- The specification `reports/Dreidimensionale Simulation der Skelettmuskeln.md` is binding. It lies in the working folder of the owner's computer and not in git: a worktree or a clone does not have it. Never change it.
- No physics engine. The methods of the simulation come from the specification and one's own work, not from outside sources. Facts about the body are looked up, and named.
- No limit is moved to pass, no pose gets a correction of its own, no failure is hidden: each is told with structure, body, pose, step, residual, least J, gap and reason.
- Joint limits, names and the bind pose stay. Weights are at least 0, add up to 1, four joints at most.
- `CLAUDE.md` and `CONTRIBUTING.md` hold. Commits name no AI as co-author and carry no hint of one.
- No trial fit in git, no pull request, no release and no force push without the owner. Fetch before every push.
- Talk to the owner in short, plain German, result first, with pictures that you have looked at yourself.

## How to work here

- **Memory.** A process of one region takes 0.9 to 1.4 GB. With 15 GB and other programs open three or four go beside each other. With less than half a GB free everything crawls, and a run in the background was ended by the system.
- **A run in the background, with low priority:** `python build/handoff/tools/run_region.py leg,hip pilot,fit,held,more,moves reference 4 1` (regions, sets, load, processes, threads each; `PIPELINE_BODY=female` for the other body). When you stop it, end its workers too.
- **What makes places invalid:** any number of `SHAPING` in `solve.py`, a mesh, an end, a joint. A change of code does not: raise `VERSION` there when it changes the form at rest. The rest of all muscles (`rest.npz`, 6 minutes) is one for all regions, so a new mesh of one muscle moves the others by a hair, and all begin anew. Collect such changes and make them together.
- **Meshes:** `uv run python -m pipeline geometry` takes 66 s for the male body and with `--body female` 120 s for the female one, which needs the male one's first.
- **Try a number or an attachment** without touching what is kept: `python build/handoff/tools/chain_try.py arm <folder> "30,0;60,0;90,0" 'ends.anconeus={"from":["humerus"],"to":["ulna"]}' const.TONE=0.2`.
- Others work on the same computer and the same repository. Stop only what you started.

### In `build/handoff/`, on the owner's computer only

| | |
|---|---|
| `brief.md` | the task in the owner's words, with all phases, limits and deliverables. Read it |
| `states/` | places at rest to start from: elbow 60 and 90, knee 40, 90 and 120, shoulder 45, elbow 90 about the right axis |
| `patches/` | the speed-up to be taken over, what its author had begun after it (single precision, not tested), and the axis of the elbow |
| `reports/` | what earlier searches for speed found |
| `pictures/` | the elbow before and after, the knee, both joints cut through |

In `build/handoff/tools/`, each with a line at its top that says how it is called:

| | |
|---|---|
| `hot_look.py`, `bare_look.py` | pictures of a place with some muscles coloured, or alone with the bones |
| `level_cut.py`, `plane_cut.py` | cuts across and along the elbow |
| `spikes_all.py`, `spike.py`, `corner.py` | sharp points, what holds them, how full and how stretched the cubes round them are |
| `stand_off2.py`, `jmin.py`, `in_bone.py`, `penn.py` | hollows, crushed tetrahedra, points in a bone, angles of the fibres |
| `trace_try.py`, `cycle.py` | the solver step by step, and what goes to and fro near rest |

Run them from the root of the repository with `PYTHONPATH=.;build/handoff/tools`. They are rough, and none is part of the project.

## Open for other machines

- **C code on a Mac:** `uv run pytest tests/test_native.py tests/test_tissue_fronts.py tests/test_tissue_cells.py tests/test_tissue_touch.py`. With Clang on Windows they pass.
- **RealityKit:** `tools/rkcheck/` does not look at the shapes yet, and the code for them in [shapes.md](integration/shapes.md) was never run. Look at the left limbs first: they share the points and moves of the right ones.
- **Frame rate on a real phone,** both bodies, three clips.
