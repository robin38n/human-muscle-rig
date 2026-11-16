# Viewer design

**Status: built (2026-11-16).**

## Brief

One page for looking at the figure and how it moves. Minimal and clearly structured, with no UI animation: the figure is the only thing that moves. Minimal means little on screen, not little care: one type scale, one spacing rhythm, and the same few controls everywhere.

## Layout

```
┌───────────────────────────────────────────────────────┬─────────────────────────────────────┐
│ [Normal│X-ray│Isolate] [Layers ▾]       [Reset view]  │ human-muscle-rig 0.1.0        EN DE │
│ [Opacity ━━●━━ 22 %]   (X-ray only)                   │ Anatomy  Poses  Joints  Moves  Debug│
│                                                       ├─────────────────────────────────────┤
│                     figure                            │ Search…                             │
│          ● handles on the joints (Joints tab)         │ ▾ Upper body                        │
│                                                       │   ▸ Traps                    3   ●  │
│                                                       │   ▾ Shoulders                3   ◉  │
│                                                       │       Deltoid, front part    R  L   │
│                                                       │       Musculus deltoideus, …        │
│     (▶) Crunch ━━━●━━━ 1.20 / 2.40 s  ¼ ½ 1×  ⟳  ✕    ├─────────────────────────────────────┤
│ attribution                                           │ Highlighted: ● Traps ✕    Clear all │
└───────────────────────────────────────────────────────┴─────────────────────────────────────┘
```

What changes the picture sits on the figure; what you choose from sits in the panel.

- **Over the figure**, as white bars: view mode and layers at the top left (they apply in every tab), the X-ray opacity below the mode it belongs to, "Reset view" at the top right (it frames the figure as posed), the player at the bottom centre while a move is chosen, and the attribution as the credit line of the picture.
- **Panel head:** the model's name and version, and the language, which is a setting of the page rather than of the view. The choice is remembered.
- **Tabs,** each an icon and a word, in the order of use: what to look at, how the figure stands, bending it by hand, how it moves, and reporting a flaw.
- Below about 720 px of width the panel moves under the figure.

## Tabs

- **Anatomy** (was "Muscles", but it also lists bones, tendons and the head): muscle groups by body region (`groups[].region`), then the bones; a layer that is a single group (tendons, head) is listed as that group. A pair shares one row: the name takes both sides, `R` and `L` take one. The second line is the Latin name; the other language is the tooltip. The lamp at the end of a row shows none, part or all of it highlighted. Search covers English, German and Latin. The highlight is summed up in a tray at the bottom, a whole group or pair as one chip, so that picking a row never moves the list. Clicking the figure toggles the structure under the pointer. A red dot on the tab says that something is highlighted.
- **Poses:** the poses of the model as a list. An own pose appears on top and leads to Joints.
- **Joints:** posing by hand, see below.
- **Moves:** the clips. Choosing one shows the player (play/pause, scrub, time, speed, loop), which stays in every tab so a muscle can be highlighted while the move runs.
- **Debug:** always shows what "Copy state" puts on the clipboard: a summary (model, view mode, layers, highlight, pose or clip and time, own angles, camera, canvas), the marked points, and below them the exact text, all following every frame drawn. The state holds everything needed to rebuild the view; `node tools/viewer-state.mjs state.json [--ui]` renders it and `window.hmr.setState` rebuilds it in the page. With "Mark points on click" a click on the figure records the structure, the point, its vertex and that vertex in the rest pose; marking only acts while this tab is open.

## Pose editing

- Opening the Joints tab starts editing and shows the handles; leaving it hides them and keeps the pose. Starting takes over whatever is shown (pose or clip frame): it is turned back into named angles, which reproduce it exactly. "Reset pose" returns to that starting point; "Copy angles" puts the pose on the clipboard as an entry for `rig/motion.yaml`.
- Handles: head, neck, chest, pelvis, and on each side shoulder, elbow, wrist, hip, knee, ankle and toes. Dragging one moves it in the screen plane. Selecting one, on the figure or in the list, shows a slider per rotation of that joint within its limits, filled from the neutral position, for twists that dragging cannot express. The wrist also has a grip slider for the fingers.
- **Colours** (`src/ui/joints.ts`): one per kind of joint, the same on both sides, the trunk in ink. The arm runs through cool colours and the leg through warm ones, each from dark at the trunk to light at the tip, so the kinds differ in lightness as well as hue; a test keeps every pair apart for full colour vision and for both kinds of red-green colour blindness, and away from the highlight red. Each handle is a white disc with a dark hairline, which reads on muscle, bone and background alike.
- The list in the tab is the legend of these colours and a second way to select. A handle shows its name while the pointer is on it and for as long as it is selected.
- Pelvis and hip only open their rotations, and are drawn as rings: moving either point would mean moving the whole figure, and the pelvis rotation turns everything above and below it. The pelvis also turns the whole figure (`root`).
- The drag solver (damped least squares, `src/engine/solver.ts`) changes only the rig's named rotations (`joints[].dof`) and keeps each in its hard range; beyond the easy range a rotation moves reluctantly, so neighbours take over. The pose rules are those of `pipeline/pose.py` (in-between joints, shoulder rhythm, collarbone follow), ported in `src/engine/rig.ts` and checked against it. Gravity (`hang`) stays pipeline-only.
- After a drag or a slider, the figure is set down on the floor like the pipeline's poses.

## Visual rules

- Red (`--accent`, the same colour as the highlight on the figure) means "highlighted" and nothing else. What is selected in the interface is dark ink; everything else is a neutral grey.
- Type: IBM Plex Sans in three weights, bundled, at 13 px for text and controls, 12 px for secondary lines and 11 px for tab labels and the credit. Latin names are italic. Numbers that change are tabular.
- Controls: quiet grey fills without borders in the panel, white bars with a soft shadow over the figure. One kind of each: button, icon button, segmented choice, slider, checkbox, switch, row.
- No transitions or animated UI. Hover, focus and pressed states change at once.
- The canvas ends at the panel, so the figure is centred in the free area.
- Every label is translated. Pose and clip names come from tables in `src/i18n.ts`; a new pose or clip shows its ID in words until it is added there.
- Click targets are at least 24 px.

## Code

`src/engine/` is plain three.js: model, palette, view, rig, solver, picking. The `Viewer` class in `src/state.svelte.ts` holds the state and applies every action to the figure at once; the Svelte components in `src/ui/` read and change it, and `src/app.css` styles them. Icons are Lucide (`@lucide/svelte`), the typeface comes from `@fontsource/ibm-plex-sans`; both are bundled, nothing is fetched from another site, and the build carries their licences.

`window.hmr` (`src/api.ts`) is the interface for the checks in `tools/`; the verification shots render with the interface hidden and must stay pixel-identical when only the interface changes. `node tools/viewer-ui-shots.mjs` saves the interface in its main states for review by eye.
