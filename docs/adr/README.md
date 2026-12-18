# Design decisions

The current decisions of human-muscle-rig with their reasons, the rules and contracts behind them, what was rejected (so that it is not tried again) and the known limits. The values, steps and formats are the code's, its configuration's and the schema's.

Read this index and then only the file you need. A file is rewritten in place when its decision changes and keeps its number; a new decision takes the next free number (7 and 13.8 are retired and stay unused). What was measured is in the commit bodies, and earlier versions are in git. Code and docs cite a decision as "ADR N", N being the number of its file; the goal and the known gaps are [ADR 14](14-goal-and-known-gaps.md).

The terms: [GLOSSARY.md](../../GLOSSARY.md). How to run: [README.md](../../README.md). The contract: [INTEGRATION.md](../INTEGRATION.md). Changes: [CHANGELOG.md](../../CHANGELOG.md). Licence evidence: [sources.md](../sources.md).

## The rig

- [1. In brief](01-in-brief.md): What the project is: scope, source, highlighting, formats, licences, name.
- [2. Decisions](02-decisions.md): D1 to D5: the missing muscles, name, copyright line, minimum iOS, the lighter model.
- [3. What the research established](03-what-the-research-established.md): Licences of the sources, mesh facts, what RealityKit loads, the limits designed for.
- [4.1. Model](04.1-model.md): One skinned mesh in four layers; structures as the unit of highlighting; the palette.
- [4.2. Rig and skinning](04.2-rig-and-skinning.md): Joints, in-between joints, soft-tissue weights, range of motion, the rest pose.
- [4.3. Animation](04.3-animation.md): Poses and clips as motion files baked at 30 fps; no motion capture.
- [4.4. Deliverables](04.4-deliverables.md): Release files, versioning of the contract, builds kept apart from the last release.
- [4.5. Pipeline](04.5-pipeline.md): What rebuilds and why, stages, caches, work done once, the role of Blender.
- [4.6. Verification](04.6-verification.md): Standards and runtime checks, and the decisions behind each check.
- [4.7. Budgets](04.7-budgets.md): Size budgets of the full model.
- [5. Rejected alternatives](05-rejected-alternatives.md): Sources, tools and techniques ruled out, each with its reason.
- [6. Risks](06-risks.md): Deformation at range ends, the palette on a phone, slow authoring, the upstream archive.
- [8. Geometry, weights, shading and x-ray](08-geometry-weights-shading-and-x-ray.md): Geometry, skin weights, shading and x-ray of the full model; generated muscles.
- [9. Shoulder, weights and body](09-shoulder-weights-and-body.md): The shoulder blade, weights, the body, folds and the ribs under the blade.
- [10. Equipment and anchoring](10-equipment-and-anchoring.md): Setups, anchors, placement on the floor and on holds, props.
- [11. Roles and stretch](11-roles-and-stretch.md): Muscle roles, intensities, attachments, wrap, and the stretch check.
- [12. Pivoting on hands and feet](12-pivoting-on-hands-and-feet.md): Turning the root about holds, contacts, pins between keys, the wrist axis.
- [13.1. Recipe: one closed surface instead of culled meshes and a core](13.1-recipe-one-closed-surface.md): The lighter model as one closed surface; the owner's requirements for it.
- [13.2. Contract](13.2-contract.md): How patches are coloured in each view mode, as metadata and schema hold it.
- [13.3. Catalog](13.3-catalog.md): Cells, depths and entries of the patch catalog, and what is left out.
- [13.4. Geometry of the lighter model](13.4-geometry-of-the-lighter-model.md): How the lighter solid, its surface and its shading are built.
- [13.5. Patches on both models](13.5-patches-on-both-models.md): How patches are found, averaged into whole regions and cut along their outlines.
- [13.6. Skin weights](13.6-skin-weights.md): The lighter model takes the full model's weights; its larger distortion.
- [13.7. Exports, checks, viewer](13.7-exports-checks-viewer.md): How patches are exported, which checks run on which model, what the viewer does.
- [13.9. The owner's decisions](13.9-the-owners-decisions.md): The owner's decisions on the lighter model.
- [14. Goal and known gaps](14-goal-and-known-gaps.md): The goal, the owner's priorities, the known gaps, what is not pursued, what is decided.
- [15. Poses and clips as data](15-poses-and-clips-as-data.md): The public motion format, the examples, `pipeline motion`, judging a clip.
- [16. The shin's rotation](16-the-shins-rotation.md): The shin turns about its own bone: its range and its link to the knee's bend.
- [17. A stance that holds](17-a-stance-that-holds.md): Reach, solving for hands and feet, the stance check, feet that bear weight.
- [18. Reference data for ports](18-reference-data-for-ports.md): The ports file: the pipeline's own values for apps that port the pose rules.
- [19. Colours that read clean](19-colours-that-read-clean.md): A structure shows one clean colour: regions, islands and shared cells.
- [20. Balance](20-balance.md): Centre of mass, support, margin, how balance is judged, known limits.
- [21. Posing in the viewer](21-posing-in-the-viewer.md): Open, save and `base`, holds, reach, keys by origin and on the stage.
- [22. The pose space](22-the-pose-space.md): `pipeline space`: where the surface fails over the ranges; the combined limits.
- [23. The view an app gives](23-the-view-an-app-gives.md): The views an app gives, `pipeline closeups`, the cut and smooth outlines.
- [24. Files for an app bundle](24-files-for-an-app-bundle.md): File names, notice, compact clip files, the skeleton key, the lighter USDZ.
- [25. The crease of the hip](25-the-crease-of-the-hip.md): Cause of the fold at the hip crease, the fix, what was rejected.
- [26. Clips made in the viewer](26-clips-made-in-the-viewer.md): The viewer's clip maker: its rules, letting go, a known limit.
- [27. Arms that reach](27-arms-that-reach.md): Arms that reach: steps, failing clearly, what a hand keeps, speed.
- [28. More anchors](28-more-anchors.md): Anchors on the skin, limb on limb, a file's own anchors, balance on them.
- [29. The shoulder](29-the-shoulder.md): Teres wrap, abduction to 170, extension: how the shoulder ends.
- [30. Hands on a bar](30-hands-on-a-bar.md): Anchors for a bar, the grip check, the elbows above the bar.
- [31. The knee's fold, the hip's crease and inward turn](31-the-knees-fold-the-hips-crease-and-inward-turn.md): Knee, hip crease and inward turn: how they deform on both models.
- [32. Compact animations](32-compact-animations.md): Compact GLB and USDZ animations, the lighter model's budget, compressed skinning.
- [33. Clips that travel and loops that close](33-clips-that-travel-and-loops-that-close.md): Letting go, pins, and the runtime for travelling clips and closed loops.
- [34. Lying on the front or side](34-lying-on-the-front-or-side.md): A figure lying down: resting by rolling, balance, the runtime.
- [35. The shoulder's far corners](35-the-shoulders-far-corners.md): Where the shoulder fails at the corners of its range; rejected fixes; known limits.
- [36. Limits by what shows](36-limits-by-what-shows.md): A check limit moves only by what shows: frames judged as poses, shares, the record.
- [37. Clips that start pinned, let go cleanly and fly](37-clips-that-start-pinned-let-go-cleanly-and-fly.md): Pins of the first key, letting go cleanly, flight.
- [38. The shoulder behind the body](38-the-shoulder-behind-the-body.md): Arms behind the body past 90 degrees: the limit, the blade, what shows.
- [39. The wrist bent back to 115, and three ranges that were not the range](39-the-wrist-bent-back-to-115.md): The wrist, hip extension and hip turn: ranges widened and what stayed.
- [40. Rings and a band](40-rings-and-a-band.md): Rings and a band: holds, placement, how they turn and are drawn.
- [41. Balance on equipment, at rest and moving](41-balance-on-equipment-at-rest-and-moving.md): Balance of figures held by props, at rest and moving: rule, measure, limits.
- [42. The body against equipment, measured through the body](42-the-body-against-equipment.md): Props judged through the body: one measure, fixtures, cost.
- [43. The female body](43-the-female-body.md): A second figure carried from the male one: ratios, one map, files, checks.

## The viewer

- [Brief](viewer-brief.md): What the viewer is for: minimal, no UI animation, desktop windows.
- [Camera](viewer-camera.md): Dragging, trackpad, keys on the stage and the View menu: each a way to every view.
- [Code](viewer-code.md): How the viewer's code is organised: engine, state, tests.
- [Compare](viewer-compare.md): The split stage: full model left, lighter right, everything shared.
- [In use and Stretched](viewer-in-use-and-stretched.md): The two toggles that paint what a pose uses and what it stretches.
- [Keyboard, help and assistive technology](viewer-keyboard-help-and-assistive-technology.md): Lists as trees, keys, the help, screen readers.
- [Layout](viewer-layout.md): What sits on the figure and what sits in the panel.
- [Models](viewer-models.md): The full and lighter models, loading and switching, the body switch.
- [Patches](viewer-patches.md): How patch cells are painted in each view mode.
- [Pose editing](viewer-pose-editing.md): The Joints tab, handles, starting from another pose, holds.
- [Tabs](viewer-tabs.md): The tabs, motion files, the library, clips made in the viewer, keys.
- [Theme and scene](viewer-theme-and-scene.md): Theme, scene and the centre of mass mark.
- [View modes](viewer-view-modes.md): Solid, x-ray and the other ways the layers show.
- [Visual rules](viewer-visual-rules.md): What the colours mean, the type scale, the spacing, no transitions.
