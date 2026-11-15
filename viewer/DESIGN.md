# Viewer design

**Status: proposed (2026-11-15), not built yet.** The viewer still has the single panel described under [Today](#today).

## Brief

One page for looking at the figure and how it moves. Minimal and clearly structured, with no UI animation: the figure is the only thing that moves.

## Layout

```
┌──────────────────────────────────────────────────────┬──────────────────────────┐
│ Normal | X-ray | Isolate      Layers ▾     en | de   │ Muscles   Poses   Moves  │
│                                                      ├──────────────────────────┤
│                                                      │ Search…                  │
│                    figure                            │ ▾ Upper body             │
│         ● handles on the joints (pose mode)          │     Chest · Shoulders …  │
│                                                      │ ▾ Core                   │
│                                                      │ ▾ Lower body             │
│                                                      │ ▸ Bones   ▸ Tendons      │
│ ▶  ━━━━━━━━●━━━━━━━━━  1.20 / 2.4 s   1×   loop      │                          │
│ Reset view                                           │ Selected: [Quads ✕]      │
└──────────────────────────────────────────────────────┴──────────────────────────┘
```

- **Toolbar** over the canvas: view mode (the opacity slider appears with X-ray), a layers menu and the language. "Reset view" sits in the corner.
- **Muscles tab:** groups by body region instead of one long list, a search over English, German and Latin names, and the selected structures as removable chips. Clicking a structure on the figure selects it.
- **Poses tab:** pose cards, `rest` included, and an "Edit pose" switch that shows the handles.
- **Moves tab:** the clips. Choosing one shows the transport bar.
- **Transport bar** under the figure whenever a clip is loaded: play/pause, scrub, time, speed, loop. It stays in every tab, so a muscle can be highlighted while the movement plays.

## Pose editing

- About 19 handles: head, neck, chest, pelvis, and on each side shoulder, elbow, wrist, hip, knee, ankle and toes. Fingers get a grip slider instead.
- Dragging moves the joint in the screen plane. The solver changes only the rig's named rotations (`joints[].dof`) and keeps them in their ranges (`joints[].limits`: `limit` is the hard range, `easy` is how far a joint goes before its neighbours help). It also drives the in-between joints (`ease`) and the shoulder rules in `drivers` (shoulder rhythm, collarbone follow). Every result is an anatomically valid pose and can be exported as angles. The pipeline bakes its poses with the same rules (`Motion.solve` in `pipeline/pose.py`); [docs/INTEGRATION.md](../docs/INTEGRATION.md), "Posing without clips", describes them.
- The selected joint opens a small box with one slider per rotation within its limits, for twists that dragging cannot express, such as turning the forearm.

## Visual rules

- Red (`--accent`, the same colour as the highlight on the figure) means "highlighted" and nothing else. Selected buttons, tabs and the language use dark ink.
- The figure is centred in the free canvas area beside the panel, not in the window.
- No transitions or animated UI.
- Every label is translated; internal IDs such as `connective` or `shell` never show.
- Disabled controls look disabled, disclosure arrows are clearly visible, and click targets are at least 24 px.

## Today

The panel as of 2026-11-15, and what the proposal changes:

- One long column holds layers, mode, clips, a button per pose and the structure list. → Toolbar and tabs. `rest` sits under Clips although it is a pose. → Poses tab.
- Red also marks the selected pose and the language. → Dark ink for those.
- The figure is centred on the window, so it sits off-centre towards the panel. → Camera view offset.
- The language switch translates only the structure list, and layers show their IDs. → All labels translated.
- Play looks enabled while it is disabled, and the ▸ arrows are barely visible.

## Open points

- **Body regions:** groups have no region in the metadata. A `region` per group in `catalog/groups.yaml`, exported with the groups, keeps apps and viewer consistent; a table in the viewer would be quicker.
- **Picking:** read the palette cell under the pointer from a 1 × 1 render target rather than ray casting the skinned mesh on the CPU.

## Where it goes in the code

`src/engine/` stays plain three.js: handles, picking and the solver go there. Tabs, transport bar and joint box are Svelte components in `src/ui/` that read and change the `Viewer` state in `src/state.svelte.ts`. `window.hmr` (`src/api.ts`) stays the interface for the checks in `tools/`.
