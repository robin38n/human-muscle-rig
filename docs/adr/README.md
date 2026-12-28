# Decisions

What was decided about human-muscle-rig, why, and what was rejected, so that it is not tried again. A title says the decision; open the file for the reasons.

A record is **read-only once accepted** ([ADR 61](61-decisions-stay-as-they-are.md)): only its status line changes. It says nothing about how things work or how well. For that:

| Question | Where |
|---|---|
| How do I use the model? | [the guide](../INTEGRATION.md) and its pages |
| Which value, which limit? | the code and its configuration in `rig/` and `catalog/` |
| What was measured, and when? | the pull request or the commit that made the change |
| Where do the numbers of the body come from? | [sources](../sources.md) |
| What does a word mean? | [glossary](../../GLOSSARY.md) |

Until 2026-12-28 these files held all of that as well: [as they were](https://github.com/robin38n/human-muscle-rig/tree/b32d007a/docs/adr). The records from before that day were distilled from them: their date is that of the first decision, and they include what was added to it until then.

- [1. Project overview](01-project-overview.md): What the project is: scope, source, highlighting, formats, licences, name.
- [2. Founding decisions D1 to D5](02-founding-decisions-d1-to-d5.md): D1 to D5: the missing muscles, name, copyright line, minimum iOS, the lighter model.
- [3. Research findings](03-research-findings.md): Licences of the sources, mesh facts, what RealityKit loads, the limits designed for.
- [4.1. Model](04.1-model.md): One skinned mesh in four layers; structures as the unit of highlighting; the palette.
- [4.2. Rig and skinning](04.2-rig-and-skinning.md): Joints, in-between joints, soft-tissue weights, range of motion, the rest pose.
- [4.3. Animation](04.3-animation.md): Poses and clips as motion files baked at 30 fps; no motion capture.
- [4.4. Deliverables](04.4-deliverables.md): Release files, versioning of the contract, builds kept apart from the last release.
- [4.5. Pipeline](04.5-pipeline.md): What rebuilds and why, stages, caches, work done once, the role of Blender.
- [4.6. Verification](04.6-verification.md): Standards and runtime checks, and the decisions behind each check.
- [4.7. Budgets](04.7-budgets.md): Size budgets of the full model.
- [5. Rejected alternatives](05-rejected-alternatives.md): Sources, tools and techniques ruled out, each with its reason.
- [6. Risks](06-risks.md): Deformation at range ends, the palette on a phone, slow authoring, the upstream archive.
- [8. Geometry, weights, shading and x-ray](08-geometry-weights-shading-and-x-ray.md): Geometry, skin weights, shading and x-ray of the full model; the trunk's muscles from release 3.0.
- [9. Shoulder, weights and body](09-shoulder-weights-and-body.md): Collarbone and blade as a chain, muscles strung between their attachments, weights and the body.
- [10. Equipment and anchoring](10-equipment-and-anchoring.md): Setups, how props look, anchors, placement on the floor and on holds.
- [11. Roles and stretch](11-roles-and-stretch.md): Muscle roles, intensities, attachments, wrap, and the stretch check.
- [12. Pivoting on hands and feet](12-pivoting-on-hands-and-feet.md): Turning the root about holds, contacts, pins between keys, the wrist axis.
- [13.1. Recipe: one closed surface instead of culled meshes and a core](13.1-recipe-one-closed-surface.md): The lighter model as one closed surface; the owner's requirements for it.
- [13.2. Patch contract](13.2-patch-contract.md): How patches are coloured in each view mode, as metadata and schema hold it.
- [13.3. Patch catalog](13.3-patch-catalog.md): Cells, depths and entries of the patch catalog, and what is left out.
- [13.4. Geometry of the lighter model](13.4-geometry-of-the-lighter-model.md): How the lighter solid, its surface and its shading are built.
- [13.5. Patches on both models](13.5-patches-on-both-models.md): How patches are found, averaged into whole regions and cut along their outlines.
- [13.6. Lighter model skin weights](13.6-lighter-model-skin-weights.md): The lighter model takes the full model's weights; its larger distortion.
- [13.7. Patch exports, checks and viewer](13.7-patch-exports-checks-and-viewer.md): How patches are exported, which checks run on which model, what the viewer does.
- [13.9. Owner decisions on the lighter model](13.9-owner-decisions-on-the-lighter-model.md): The owner's decisions on the lighter model.
- [14. Goal and known gaps](14-goal-and-known-gaps.md): The goal, the owner's priorities, the known gaps, what is not pursued, what is decided.
- [15. Poses and clips as data](15-poses-and-clips-as-data.md): The public motion format, the examples, `pipeline motion`, judging a clip.
- [16. Shin rotation and knee coupling](16-shin-rotation-and-knee-coupling.md): The shin turns about its own bone: its range and its link to the knee's bend.
- [17. Reach solving and stance check](17-reach-solving-and-stance-check.md): Reach, solving for hands and feet, the stance check, feet that bear weight.
- [18. Reference data for ports](18-reference-data-for-ports.md): The ports file: the pipeline's own values for apps that port the pose rules.
- [19. Structure colours: regions, islands, shared cells](19-structure-colours-regions-islands-shared-cells.md): A structure shows one clean colour: regions, islands and shared cells.
- [20. Balance](20-balance.md): Centre of mass, support, margin, how balance is judged, known limits.
- [21. Posing in the viewer](21-posing-in-the-viewer.md): Open, save and `base`, holds, reach, keys by origin and on the stage.
- [22. Pose space and combined limits](22-pose-space-and-combined-limits.md): What a body can take: ranges, the rules between them with their sources, contact shapes; `pipeline space`: where the surface fails over what is left.
- [23. App views, closeups and outline cuts](23-app-views-closeups-and-outline-cuts.md): The views an app gives, `pipeline closeups`, the cut and smooth outlines.
- [24. Files for an app bundle](24-files-for-an-app-bundle.md): File names, notice, compact clip files, the skeleton key, the lighter USDZ.
- [25. Hip crease fold](25-hip-crease-fold.md): Cause of the fold at the hip crease, the fix, what was rejected.
- [26. Clips made in the viewer](26-clips-made-in-the-viewer.md): The viewer's clip maker: its rules, letting go, a known limit.
- [27. Arm reach solver](27-arm-reach-solver.md): Solving how an arm reaches its hold: steps, failing clearly, what a hand keeps, speed.
- [28. Skin anchors and limb-on-limb holds](28-skin-anchors-and-limb-on-limb-holds.md): Anchors on the skin, limb on limb, a file's own anchors, balance on them.
- [29. Shoulder range: wrap, abduction, extension](29-shoulder-range-wrap-abduction-extension.md): Abduction to 170, extension: how the shoulder ends.
- [30. Hands on a bar](30-hands-on-a-bar.md): Anchors for a bar, the grip check, the elbows above the bar.
- [31. Knee fold, hip crease and hip internal rotation](31-knee-fold-hip-crease-and-hip-internal-rotation.md): Knee, hip crease and inward turn: how they deform on both models.
- [32. Compact animations](32-compact-animations.md): Compact GLB and USDZ animations, the lighter model's budget, compressed skinning.
- [33. Travelling clips and closed loops](33-travelling-clips-and-closed-loops.md): Letting go, pins, and the runtime for travelling clips and closed loops.
- [34. Lying on the front or side](34-lying-on-the-front-or-side.md): A figure lying down: resting by rolling, balance, the runtime.
- [35. Shoulder range corners](35-shoulder-range-corners.md): Where the shoulder fails at the corners of its range; rejected fixes; known limits.
- [36. Limits by what shows](36-limits-by-what-shows.md): A check limit moves only by what shows: frames judged as poses, shares, the record.
- [37. Pinned starts, let-go and flight in clips](37-pinned-starts-let-go-and-flight-in-clips.md): Pins of the first key, letting go cleanly, flight.
- [38. Shoulder extension behind the body](38-shoulder-extension-behind-the-body.md): Arms behind the body past 90 degrees: the limit, the blade, what shows.
- [39. Wrist extension to 115 degrees and hip ranges](39-wrist-extension-to-115-degrees-and-hip-ranges.md): The wrist, hip extension and hip turn: ranges widened and what stayed.
- [40. Rings and a band](40-rings-and-a-band.md): Rings and a band: holds, placement, how they turn and are drawn.
- [41. Balance on equipment, at rest and moving](41-balance-on-equipment-at-rest-and-moving.md): Balance of figures held by props, at rest and moving: rule, measure, limits.
- [42. Body-equipment contact measured through the body](42-body-equipment-contact-measured-through-the-body.md): Props judged through the body: one measure, fixtures, cost.
- [43. Female body derived from the male](43-female-body-derived-from-the-male.md): A second figure carried from the male one: ratios, one map, files, checks.
- [45. Face, eyes and ears](45-face-eyes-and-ears.md): The muscles of face and jaw as sheets of fibres, eyes by formula, cartilages, a head without a face, what lies in which file, what the lighter model keeps.
- [46. Regional muscle mechanics](46-regional-muscle-mechanics.md): Muscles as volumes in equilibrium: how, by which limits and poses it is judged, how far it is. In progress.

## The viewer

- [46. The viewer keeps a plain engine apart from its interface](46-viewer-plain-engine.md)
- [47. The interface is quiet, and colour has meaning](47-viewer-quiet-interface.md)
- [48. What changes the picture sits on the figure, what one chooses from in the panel](48-viewer-layout.md)
- [49. One viewer with a second layout for phones](49-viewer-on-a-phone.md)
- [50. Everything in the viewer works by keyboard and assistive technology](50-viewer-keyboard-and-assistive-technology.md)
- [51. The figure stays in the picture](51-viewer-figure-in-the-picture.md)
- [52. The camera behaves like CAD and medical image viewers](52-viewer-camera-conventions.md)
- [53. Pictures for checks do not depend on the visitor](53-viewer-reference-picture.md)
- [54. A copied state rebuilds what was seen](54-viewer-copied-state.md)
- [55. The figure shows first, the rest loads as needed](55-viewer-figure-first.md)
- [56. The online viewer shows the released model](56-viewer-hosting.md)
- [57. The other side is mirrored at one place](57-viewer-other-side.md)
- [58. A choice counts at once and is drawn on its way](58-viewer-transitions.md)
- [59. Whatever is hidden says so](59-viewer-hidden-says-so.md)
- [60. The viewer works out its own shade for every picture](60-viewer-shading.md)
- [21. The viewer poses by the same rules as the pipeline](21-viewer-poses-by-the-same-rules.md)
- [26. A clip made in the viewer is an ordinary motion file](26-clips-made-in-the-viewer.md)

## Superseded

- [14. The goal is a body to pose, not a catalogue of movements](14-goal.md)
- [11. Which muscles work is given, what stretches is computed](11-roles-and-stretch.md)
- [13.5. Deep muscles show as patches on what covers them](13.5-deep-muscles-as-patches.md)
- [63. How hard muscles work is worked out from the pose](63-muscle-work-is-worked-out.md)
- [4.5. Results are reused by what made them, and builds repeat to the byte](04.5-kept-results-and-repeatable-builds.md)
- [66. Compiled parts are plain Rust, without packages](66-compiled-parts-are-rust.md)

## A new record

Only for what [deserves one](../../CONTRIBUTING.md#when-a-decision-needs-a-record). It comes with the change that makes the decision, and merging accepts it. It takes the highest number and one more, and the next if another change was merged with that one first; 44 is taken by a branch, and gaps are not filled. Docs cite it as "ADR N", code does not: a decision that is replaced gets a new number.

```
# NN. The decision in a sentence

Accepted YYYY-MM-DD

The problem that made a decision necessary, in one to three sentences.

**Decision.** What holds from now on, in words that survive a change of values, names and code.

**Rejected.**
- Another way: why not, in one clause.

**Consequences.** What it costs, and what a contributor has to do because of it.
```

At most 200 words, 25 in a sentence, and links only to other records. Write as in Simplified Technical English (ASD-STE100), without its word list: one idea in a sentence, active, in the present tense, and always the same word for the same thing ([glossary](../../GLOSSARY.md)). When a new record replaces an old one, the old one's third line becomes this, and its line above moves to "Superseded":

```
Accepted YYYY-MM-DD. Superseded by [ADR NN](NN-name.md).
```

A decision given up without another in its place says `Withdrawn: why` there instead.
