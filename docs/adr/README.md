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

## The project

- [65. The goal is a body to pose, and only the full model is judged](65-only-the-full-model-is-judged.md)
- [1. Only permissively licensed sources](01-permissive-sources.md)
- [2. Trunk muscles that release 4.0 lacks come from release 3.0](02-trunk-muscles-from-release-3.md)
- [61. Decisions are records that stay as they are](61-decisions-stay-as-they-are.md)

## The figure

- [4.1. One skinned mesh, highlighted through a palette texture](04.1-one-mesh-and-a-palette.md)
- [8. Soft tissue is meshed and weighted as one](08-soft-tissue-on-one-lattice.md)
- [43. The female body is derived from the male one](43-female-body-from-the-male.md)
- [45. The face is made by script, in files of its own](45-face-eyes-and-ears.md)
- [13.1. The lighter model is one closed surface](13.1-lighter-model-is-one-surface.md)
- [62. Deep muscles at work show through glass, not as patches](62-deep-muscles-through-glass.md)
- [19. A structure shows one clean colour](19-one-clean-colour.md)

## Joints and muscles

- [4.2. Joints come from the bones and are posed in anatomical angles](04.2-joints-from-the-bones.md)
- [9. The shoulder moves as a chain, its muscles run between their attachments](09-shoulder-girdle.md)
- [25. Pectineus is weighted by its distance from the hip](25-pectineus-at-the-hip-crease.md)
- [31. The calf is handed over along the shin](31-calf-in-a-deep-knee-bend.md)
- [69. The outer hamstring runs over the bent knee on a joint of its own](69-outer-hamstring-rides-over-the-knee.md)
- [73. The knee bends about one axis, and the kneecap hangs half way](73-knee-bends-about-one-axis.md)
- [16. The shin turns about its own bone, the further the more the knee is bent](16-shin-rotation.md)
- [29. An arm's angles mean the same with and without load](29-shoulder-angles-ignore-load.md)
- [39. A joint range widens only for a case that needs it](39-ranges-widen-for-a-case.md)
- [22. What a body can take is data](22-limits-of-a-pose-are-data.md)
- [74. Ranges count between the bones and end where people do](74-ranges-end-where-people-do.md)
- [71. The limbs' muscles get their shape from volumes solved before a release](71-muscles-from-solved-volumes.md)

## Poses, holds and clips

- [4.3. Movements are authored, not captured](04.3-movements-are-authored.md)
- [15. Poses and clips are data](15-poses-and-clips-as-data.md)
- [10. Equipment is plain shapes beside the figure, which is placed to meet them](10-equipment-and-holds.md)
- [28. Any place on the skin can hold, also another limb](28-holds-on-the-skin.md)
- [30. Each way of taking a bar is an anchor of its own](30-hands-on-a-bar.md)
- [40. Rings and a band are shown truthfully or refused](40-rings-and-a-band.md)
- [12. The figure turns to meet its holds](12-turning-to-meet-holds.md)
- [27. Limbs bend to reach their holds](27-limbs-that-reach.md)
- [34. A figure lying on its trunk rolls to rest](34-lying-on-the-trunk.md)
- [33. A key may let go of a hold](33-letting-go-within-a-clip.md)
- [37. A clip may start pinned, and may fly](37-pinned-starts-and-flight.md)

## What is judged

- [4.6. One set of checks, the same at home and at GitHub](04.6-one-set-of-checks.md)
- [36. Check limits follow what shows](36-limits-follow-what-shows.md)
- [23. The model is judged in the views an app gives](23-judged-in-the-views-an-app-gives.md)
- [17. A stance is judged, the knees only over feet that bear weight](17-stance-check.md)
- [20. Whatever something holds is judged for balance](20-balance.md)
- [41. A figure held by equipment is judged by statics](41-balance-on-equipment.md)
- [42. Contact with equipment is measured through the body](42-contact-measured-through-the-body.md)
- [64. How hard muscles work is worked out as physics](64-muscle-work-is-physics.md)

## Files and builds

- [5. Our own writers make the GLB and USDZ](05-own-writers.md)
- [4.4. A release is a contract that apps pin](04.4-a-release-is-a-contract.md)
- [68. Results are reused by what made them, and models change only on purpose](68-models-change-on-purpose.md)
- [67. Numerical work is done in Rust](67-numerical-work-is-rust.md)
- [72. The tissue solver is written once, for the graphics card and the processor](72-one-tissue-solver-for-card-and-processor.md)
- [4.7. Every model file has a size budget](04.7-size-budgets.md)
- [24. Release files are made to sit in an app bundle](24-files-for-an-app-bundle.md)
- [32. Animations keep only the keys a player needs](32-animations-keep-the-keys-needed.md)
- [18. Ports are tested against the pipeline's own values](18-reference-data-for-ports.md)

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
- [70. The kneecap glides on the thigh bone on a joint of its own](70-kneecap-glides-on-the-thigh-bone.md)
- [38. The arm takes the blade's share behind the body](38-arm-behind-the-body.md)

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
