# Viewer design

**Status: built (2026-11-15).**

## Brief

One page for looking at the figure and how it moves. Minimal and clearly structured, with no UI animation: the figure is the only thing that moves.

## Layout

```
┌──────────────────────────────────────────────────────┬──────────────────────────────┐
│ Normal | X-ray | Isolate      Layers ▾     en | de   │ Muscles  Poses  Moves  Debug │
│                                                      ├──────────────────────────────┤
│                                                      │ Search…                      │
│                    figure                            │ ● Quads ✕  Clear             │
│         ● handles on the joints (pose mode)          │ ▼ Upper body                 │
│                                                      │   ▶ Chest · ▶ Shoulders …    │
│                                                      │ ▼ Core   ▼ Lower body        │
│                                                      │ ▶ Bones  ▶ Tendons  ▶ Head   │
│ ▶  Crunch  ━━━━━●━━━━━  1.20 / 2.4 s  0.25× 0.5× 1×  │                              │
│ Reset view                                           │ attribution                  │
└──────────────────────────────────────────────────────┴──────────────────────────────┘
```

- **Toolbar** over the canvas: view mode (the opacity slider appears with X-ray), a layers menu and the language. "Reset view" in the corner frames the figure as it is posed.
- **Muscles tab:** groups by body region (`groups[].region`), then bones, tendons and the head; a search over English, German and Latin names; the highlight as removable chips (a whole group as one chip). Clicking the figure toggles the structure under the pointer.
- **Poses tab:** a card per pose and an "Edit pose" switch. "Copy angles" puts the pose on the clipboard as an entry for `rig/motion.yaml`.
- **Moves tab:** the clips. Choosing one shows the transport bar (play/pause, scrub, time, speed, loop), which stays in every tab so a muscle can be highlighted while the movement plays.
- **Debug tab:** "Copy state" puts everything needed to rebuild the view on the clipboard: model version, viewport, camera (and the same view as a verification shot), mode, layers, highlight, pose or clip and time, the named angles of what is shown, and marked points. With "Mark points on click" a click on the figure records the structure, the point, its vertex and that vertex in the rest pose. `node tools/viewer-state.mjs state.json [--ui]` renders a copied state; `window.hmr.setState` rebuilds it in the page.

## Pose editing

- Handles: head, neck, chest, pelvis, and on each side shoulder, elbow, wrist, hip, knee, ankle and toes. Dragging one moves it in the screen plane; clicking one opens a box with a slider per rotation of that joint within its limits, for twists that dragging cannot express. The wrist box also has a grip slider for the fingers.
- The drag solver (damped least squares, `src/engine/solver.ts`) changes only the rig's named rotations (`joints[].dof`) and keeps each in its hard range; beyond the easy range a rotation moves reluctantly, so neighbours take over. The pose rules are those of `pipeline/pose.py` (in-between joints, shoulder rhythm, collarbone follow), ported in `src/engine/rig.ts` and checked against it. Gravity (`hang`) stays pipeline-only.
- Pelvis and hip only open their rotations: moving either point would mean moving the whole figure, and the pelvis rotation turns everything above and below it. The pelvis box also turns the whole figure (`root`).
- After a drag or a slider, the figure is set down on the floor like the pipeline's poses.
- Starting to edit takes over whatever is shown (pose or clip frame): it is turned back into named angles, which reproduce it exactly.

## Visual rules

- Red (`--accent`, the same colour as the highlight on the figure) means "highlighted" and nothing else. Selected buttons, tabs and cards use dark ink.
- The canvas ends at the panel, so the figure is centred in the free area.
- No transitions or animated UI.
- Every label is translated. Pose and clip names come from tables in `src/i18n.ts`; a new pose or clip shows its ID in words until it is added there.
- Disabled controls look disabled, disclosure arrows are clearly visible, and click targets are at least 26 px high.

## Code

`src/engine/` is plain three.js: model, palette, view, rig, solver, picking. The `Viewer` class in `src/state.svelte.ts` holds the state and applies every action to the figure at once; the Svelte components in `src/ui/` read and change it. `window.hmr` (`src/api.ts`) is the interface for the checks in `tools/`; the verification shots render with the interface hidden and must stay pixel-identical when only the interface changes.
