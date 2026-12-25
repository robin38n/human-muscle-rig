# Design decisions

The current decisions of human-muscle-rig with their reasons, the rules and contracts behind them, what was rejected (so that it is not tried again) and the known limits. The values, steps and formats are the code's, its configuration's and the schema's.

Read this index and then only the file you need. A file is rewritten in place when its decision changes and keeps its number; a new decision takes the next free number (7 and 13.8 are retired and stay unused). What was measured is in the commit bodies, and earlier versions are in git. Code and docs cite a decision as "ADR N", N being the number of its file; the goal and the known gaps are [ADR 14](14-goal-and-known-gaps.md).

The terms: [GLOSSARY.md](../../GLOSSARY.md). How to run: [README.md](../../README.md). The contract: [INTEGRATION.md](../INTEGRATION.md) and its pages in [integration/](../integration/). Changes: [CHANGELOG.md](../../CHANGELOG.md). Licence evidence: [sources.md](../sources.md).

## The rig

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
- [44. Skin and fat](44-skin-and-fat.md): The skin and the subcutaneous fat over the full model: thickness by study, depots, her outline and breasts, weights over the range of motion, what a shown cover hides.
- [45. Face, eyes, ears and hair](45-face-eyes-and-ears.md): The muscles of face and jaw as sheets of fibres, eyes by formula, cartilages, the skin's face and its colours, hair, a head without a face, what lies in which file, what the lighter model keeps.

## The viewer

- [Purpose and principles](viewer-purpose-and-principles.md): What the viewer is for: minimal, only the figure and its view move, a desktop window or a phone.
- [Camera](viewer-camera.md): What keeps the figure in the picture; mouse, trackpad, keys, axes and View menu: each a way to every view.
- [Code structure](viewer-code-structure.md): How the viewer's code is organised: engine, state, tests.
- [Compare](viewer-compare.md): The split stage: full model left, lighter right, everything shared.
- [Hosting](viewer-hosting.md): Where the viewer is online, what it shows, when and how it is published.
- [In use and Stretched](viewer-in-use-and-stretched.md): The two toggles that paint what a pose uses and what it stretches.
- [Keyboard, help and assistive technology](viewer-keyboard-help-and-assistive-technology.md): Lists as trees, keys, the help, screen readers.
- [Layout](viewer-layout.md): What sits on the figure, at the pointer and in the panel.
- [Models](viewer-models.md): The full and lighter models, loading and switching, the body switch.
- [On a phone](viewer-phone.md): The layout for a phone: the sheet, the tools in words, fingers, what is left out.
- [The other side](viewer-other-side.md): The switch that shows a pose or clip mirrored: where, the camera, editing.
- [Patches](viewer-patches.md): How patch cells are painted in each view mode.
- [Pose editing](viewer-pose-editing.md): The Joints tab, handles, starting from another pose, holds.
- [Tabs](viewer-tabs.md): The tabs, motion files, the library, clips made in the viewer, keys.
- [Theme and scene](viewer-theme-and-scene.md): Theme, the studio, the shadow on the floor, the grid and the centre of mass mark.
- [Transitions](viewer-transitions.md): How the figure and the view get from one pose or clip to the next.
- [View modes](viewer-view-modes.md): Solid, x-ray and the other ways the layers show; structures hidden one by one.
- [Visual rules](viewer-visual-rules.md): What the colours mean, the type scale, the spacing, no animated controls.
