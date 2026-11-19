# Viewer design

**Status: built (2026-11-16); the lighter model and the patches added 2026-11-19, then the comparison of both models and the switch In use.**

## Brief

One page for looking at the figure and how it moves. Minimal and clearly structured, with no UI animation: the figure is the only thing that moves. Minimal means little on screen, not little care: one type scale, one spacing rhythm, and the same few controls everywhere. It runs locally (`pnpm viewer` in a clone), so the target is a desktop window, down to a narrow one; phone viewports are not a goal while the viewer is not hosted. If it is ever hosted, phone viewports and touch need their own pass.

## Layout

```
┌─────────────────────────────────────────────────────────────────────────────┬─────────────────────────────────────┐
│ [Solid│X-ray│Isolate] [Full│Lite│Compare] [Layers ▾] [Scene ▾] [Reset view] │ human-muscle-rig 0.1.0   ☾  EN DE   │
│ [Opacity ━━●━━ 22 %]   (X-ray only)                                         │ Anatomy  Poses  Joints  Moves  Debug│
│ [Click selects: Bones│All layers]                                            │                                     │
│                                                                             ├─────────────────────────────────────┤
│                     figure                                                  │ Search…                             │
│          ● handles on the joints (Joints tab)                               │ ▾ Upper body                        │
│                                                                             │   ▸ Traps                    3   ●  │
│                                                                             │   ▾ Shoulders                3   ◉  │
│                                                                             │       Deltoid, front part    R  L   │
│                                                                             │       Musculus deltoideus, …        │
│     (▶) Crunch ━━━●━━━ 1.20 / 2.40 s  ¼ ½ 1×  ⟳  ✕                          ├─────────────────────────────────────┤
│ attribution                                                                 │ Highlighted: ● Traps ✕    Clear all │
└─────────────────────────────────────────────────────────────────────────────┴─────────────────────────────────────┘
```

What changes the picture sits on the figure; what you choose from sits in the panel.

- **Over the figure**, as bars in the surface colour: view mode, model (Full, Lite or Compare), layers, scene and the switches In use and Stretched at the top left (they apply in every tab), the X-ray options below the mode they belong to, "Reset view" at the top right (it frames the figure as posed), the legend of the two switches at the bottom right while one is on, above the player at the bottom centre while a move is chosen, and the attribution as the credit line of the picture.
- **Panel head:** the model's name and version, the theme (light, dark or as the system) and the language, which are settings of the page rather than of the view. Both are remembered.
- **Tabs,** each an icon and a word, in the order of use: what to look at, how the figure stands, bending it by hand, how it moves, and reporting a flaw.
- Below about 720 px of width the panel moves under the figure.
- **The bar at narrow stages** (measured on the stage, not the window; the widths leave room for the longer German labels). It gives up, in this order: below 1145 px the label of "Reset view" (an icon), below 1010 px those of the switches In use and Stretched (their dots stay), below 870 px the chevrons of the menus, below 830 px their labels, below 740 px the names of the model switch (icons: a figure, a feather, two columns; the names stay as tooltips and for screen readers), and below 670 px the room between the buttons. Below about 615 px it breaks into two rows (the first row keeps the view mode and the model). A menu that would pass the right edge of the stage opens towards the left instead (`src/ui/inside.ts`).

## Tabs

- **Anatomy** (was "Muscles", but it also lists bones, tendons and the head): muscle groups by body region (`groups[].region`), then the bones; a layer that is a single group (tendons, head) is listed as that group. A pair shares one row: the name takes both sides, `R` and `L` take one. The second line is the Latin name; the other language is the tooltip. The lamp at the end of a row shows none, part or all of it highlighted. Search covers English, German and Latin and lists the matching groups first, then the matching single structures, each section with its count; a single structure names its group, and one that is the only row of a matching group is not listed again. The highlight is summed up in a tray at the bottom, a whole group or pair as one chip, so that picking a row never moves the list. Clicking the figure toggles the structure under the pointer; hidden layers are never picked. A click on a patch (below) takes the highlighted structures of that patch away, so that a red spot clears, and otherwise picks the covering structure, which is what the patch shows. The lists show what the model drawn shows (see Models): a structure it has neither surface nor patch for is left out, with the groups and sections that become empty, and one that stays highlighted keeps its chip. A red dot on the tab says that something is highlighted.
- **Poses:** the poses of the model as a list. An own pose appears on top and leads to Joints.
- **Joints:** posing by hand, see below.
- **Moves:** the clips. Choosing one shows the player (play/pause, scrub, time, speed, loop), which stays in every tab so a muscle can be highlighted while the move runs.
- **Debug:** always shows what "Copy state" puts on the clipboard: a summary (model and which of the two or both, view mode, layers, highlight, pose or clip and time, own angles, camera, canvas), the marked points, and below them the exact text, all following every frame drawn. The state holds everything needed to rebuild the view; `node tools/viewer-state.mjs state.json [--ui]` renders it and `window.hmr.setState` rebuilds it in the page. With "Mark points on click" a click on the figure records the structure, the point, its vertex and that vertex in the rest pose; marking only acts while this tab is open.

## View modes

- **Solid** (mode id `normal`): everything opaque. **X-ray:** bones and what is highlighted are solid, the soft layers a veil whose opacity the slider sets from 0 to 100 %. At 0 the veil is not drawn and the picture is that of **Isolate**, which shows the bones and what is highlighted; the mode stays X-ray so the slider stays in hand.
- In X-ray, "Click selects" decides what a click on the figure takes: **Bones**, the first thing drawn solid (bones and what is already highlighted), or **All layers**, the frontmost structure as in Solid. The choice is remembered. Isolate always behaves like "Bones".

## Models

- The metadata describes two models (`variants`): the full one and the lighter one, one closed surface in one part, double-sided, with the solid view only (docs/DESIGN.md §13). Both load at the start, so that switching, `hmr.setVariant` and `setState` are immediate; the page shows one and hides the other, or both in the comparison (below). They share the skeleton, the palette, the clips and the poses, so the pose, the time of a clip, the own pose, the highlight, the roles and the stretch go over to the other one unchanged. A page without `variants.lite` in the metadata has no choice.
- **Model** is a switch of its own beside the view mode, in the same segmented style: **Full | Lite | Compare**. It shows only where the build has a lighter model, and its narrow forms are described under Layout.
- On Lite and in Compare, **X-ray and Isolate are dimmed** and say why in their tooltips, and so is **Layers**, because it is one part. Switching to Lite from X-ray or Isolate falls back to Solid and does not go back. The layers chosen belong to the full model and are there when it returns.
- The lists (Anatomy, search, the chips' groups) show what the model drawn shows: structures with surface of their own there (`variants`; none means both) and the deep ones that its patches show. On Lite a note under the list says so; in Compare it lists what either model shows. The lighter model's hands and feet are rows of the hand and foot groups there and not on the full model.
- The Debug state records `variant`, `compare` and the file of the model drawn; `setState` and `tools/viewer-state.mjs` rebuild it, and a state without `variant` leaves the model as it is. `?glb=<file>` replaces the GLB of the model it belongs to and starts on that model, which `tools/viewer-skin-check.mjs --lite` uses.

## Compare

The third choice of the model switch splits the stage in two: the full model on the left, the lighter one on the right, each named quietly in the corner of its pane ("Full", "Lite") with a hairline between them. Everything is shared, so that the two differ only in the model:

- **One state.** Pose, clip, clip time and playback, highlight, roles, stretch, equipment, holds and the own pose of the Joints tab are the viewer's; every action sets the pose of both figures (`#setPose`). The structure lists cover what either model shows. Grounding, taking a pose over and the holds follow the full model, which is `variant` while Compare is on.
- **One camera.** One camera is drawn twice, into the two halves of the canvas (`View.split`: two viewports and scissors, the aspect of a half). Orbiting, panning or zooming in either half moves both, and the figures stay as large and as centred as before: entering Compare keeps the camera. A wide pose may be cut at the sides of a half; "Reset view" frames the figure for it.
- **Selecting.** A click asks the model of the pane it falls in (its picker draws that figure alone) and toggles the structure in the highlight, which one palette paints on both. Marking points in the Debug tab works in either half.
- **Joints.** The handles show on both halves, each as its own half projects it. A drag in either half moves the shared angles through the ray of the half it began in, so the other figure follows at once. The selected handle and its name show on both; the name under the pointer in its own half.
- **Modes.** The lighter model has the solid view only, so Compare has it too: X-ray, Isolate and Layers are dimmed with the reason in their tooltips, and entering from X-ray or Isolate falls back to Solid. The full half draws every layer, whatever the Layers menu had chosen; that choice is kept and applies again when the full model is drawn alone.
- **Narrow stages.** The halves stay side by side down to 320 px of stage width, because a figure is taller than wide and a half of the width at the full height shows it larger than the full width at half the height (the bar breaks into rows before that, see Layout). Below 320 px they stack, the full model on top (`STACK_BELOW` in `src/engine/panes.ts`).
- **Debug state.** It records `compare` (with `variant` "full"); `setState` and `tools/viewer-state.mjs` rebuild it. A state that names `variant` alone, as those from before Compare do, ends the comparison; one that names neither leaves the display as it is. `hmr.setCompare(on)` is the interface for the checks; `hmr.setVariant` ends the comparison.
- **Not a shot.** Compare is a mode of the interface: the verification shots render one model at a time and are untouched.

## Patches

- The palette paints patch cells by the rule of the contract (`src/engine/palette.ts`, docs/INTEGRATION.md "The lighter model and patches") on both models: in Solid the highlight of the covering or of a deep structure, then the strongest role of them (`hmr.setRoles`, In use and the stretch) at its highest intensity among them, then the covering structure's own paint; in X-ray and Isolate a patch copies its covering cell, on the veil too, so that the deep structure shows itself there and nothing bleeds into the veil.

## In use and Stretched

- Two switches over the figure, after the Scene menu, in the same style, on together or alone; they follow every pose, clip frame and own pose, apply in every tab and in both models, and are recorded in the debug state (`use`, `stretched`). Each dot is the colour it paints in at full strength, framed by a hairline, and the tooltip says what it shows.
- **In use** paints the muscles the pose or clip uses, the example data of the metadata (`use`, docs/DESIGN.md §11): each in its role's colour, drives, assists or holds, from a light colour for little to the role's own colour for hard. A pose or clip without data paints nothing and says so in the legend. An own pose of the Joints tab keeps the data of the pose or clip frame it was taken over from; the debug state records that one (`useFrom`) for an own pose.
- **Stretched** paints in blue the muscles and tendons that the pose shown lengthens to at least `stretch.threshold` times their rest length (`src/engine/stretch.ts`, the same as the pipeline), light just past it and full from `stretch.full` on. Its tooltip says the threshold.
- **Legend.** While either switch is on, a small panel under them, as wide as they are, shows a ramp for each role the data uses and for the stretch, light to dark, and one line on how to read them ("Light: little, dark: hard."). It sits in the bar as the X-ray options do, and holds no control.
- In X-ray and Isolate the coloured structures are drawn solid, like highlighted ones; in Solid a muscle under a fascia lights the fascia too, at the highest intensity among those beneath. The highlight wins where both apply, and a structure with several roles shows the first of drives, assists, holds, stretched. In Compare one palette paints both halves, so they show the same colours.
- Apps give their own roles through `hmr.setRoles`, as lists or with intensities; they add to what the switches show, with the colours and the order of precedence of `src/engine/roles.ts`. Tests keep the full colours apart from each other, every colour from light to full apart from the highlight, the muscle grey and the pale layers, and stretched apart from the activation, for full colour vision and both kinds of red-green colour blindness.

## Theme and scene

- **Theme:** the button beside the language shows the one in use and opens the three. The colours are custom properties in `:root` of `src/app.css`; `:root[data-theme="dark"]` gives each role its dark value. The accent is the same red in both, and the figure and the joint handles keep their colours. `index.html` sets the saved theme before the first paint. A test (`src/look.test.ts`) holds every pairing of text and ground to WCAG AA in both themes and the stage to the colour the engine paints.
- **Scene** (menu next to Layers): the floor, off or a grid at the height the poses are set down on, with a line every 10 cm and a stronger one every metre, fading out 6 m from the origin; and the background, plain or a horizon, a soft gradient of ground and sky that follows the camera. A first visit shows the grid in front of the plain background; the choice is remembered.
- Floor and sky (`src/engine/backdrop.ts`) are on their own three.js layer, which only the view's own pass draws: clicks, marked points and "Reset view" do not see them. The floor is drawn after everything solid and before the X-ray veils.
- **Reference picture:** with the interface hidden (`hmr.setUiVisible(false)`) the stage is light, without floor and with the plain background, whatever was chosen, so the verification shots do not depend on the visitor. The debug state records `theme` (as shown) and `scene`; `setState` shows them without changing what is remembered, and a state copied before they were recorded shows the reference picture.

## Pose editing

- Opening the Joints tab starts editing and shows the handles; leaving it hides them and keeps the pose. Starting takes over whatever is shown (pose or clip frame): it is turned back into named angles, which reproduce it exactly. "Reset pose" returns to that starting point; "Copy angles" puts the pose on the clipboard as an entry for a file in `rig/motion/`.
- Handles: head, neck, chest, pelvis, and on each side shoulder, elbow, wrist, hip, knee, ankle and toes. Dragging one moves it in the screen plane. Selecting one, on the figure or in the list, shows a slider per rotation of that joint within its limits, filled from the neutral position, for twists that dragging cannot express. The wrist also has a grip slider for the fingers: the three joints of each finger and of the thumb.
- **Colours** (`src/ui/joints.ts`): one per kind of joint, the same on both sides, the trunk in ink. The arm runs through cool colours and the leg through warm ones, each from dark at the trunk to light at the tip, so the kinds differ in lightness as well as hue; a test keeps every pair apart for full colour vision and for both kinds of red-green colour blindness, and away from the highlight red. Each handle is a white disc with a dark hairline, which reads on muscle, bone and background alike.
- The list in the tab is the legend of these colours and a second way to select. A handle shows its name while the pointer is on it and for as long as it is selected.
- Pelvis and hip only open their rotations, and are drawn as rings: moving either point would mean moving the whole figure, and the pelvis rotation turns everything above and below it. The pelvis also turns the whole figure (`root`).
- The drag solver (damped least squares, `src/engine/solver.ts`) changes only the rig's named rotations (`joints[].dof`) and keeps each in its hard range; beyond the easy range a rotation moves reluctantly, so neighbours take over. The pose rules are those of `pipeline/pose.py` (in-between joints, shoulder rhythm, collarbone follow), ported in `src/engine/rig.ts` and checked against it. Gravity (`hang`) stays pipeline-only.
- After a drag or a slider, the figure is set down on the floor like the pipeline's poses, unless it keeps its holds (below).
- A selected joint shows two groups that fold away: **Rotations** (the sliders above) and **Position**. Every slider ends with a reset that returns that one value to where the editing started, the reference of "Reset pose", and is only active when the value differs. The grip has one too.
- **Position** tells where the handle is in whole centimetres: its height above the floor, how far left or right of the midline, and how far in front of or behind the middle of the pelvis. The last two are measured along the floor the way the pelvis faces, so a figure that is turned keeps its own sides (`src/engine/position.ts`). The values follow a drag on the figure, every slider and the setting down on the floor.
- A position slider asks the drag solver for a point. Its own axis comes first; the other two give way only as far as the chain needs (a knee that is raised swings forward) and return when the slider does. Its range is the reach of the bones a drag turns, around the topmost of those joints and not below the floor. Thumb and number show what was reached, so a joint limit stops both. Resetting an axis aims at where the handle was on that axis; where the rotations it started with lead there, they are used, which is exact.
- Pelvis and hip show their position without sliders and say why.
- **Holds.** An own pose taken over from a pose or clip frame with holds keeps them: the targets of the metadata, and a pin where its anchor is in the frame taken over. Every change of a joint (slider, grip, drag) places the figure anew by them (`src/engine/holds.ts`, the pipeline's placement, checked against it): the root moves, and turns where moving is not enough, so that hands stay on the bar, and palms, feet, a knee or the back on the floor or the wall, free to slide along the bar or on the plane. The turn goes into the root's angles, so the angles describe what is shown. A drag sees the figure placed, so the handle follows the pointer while the holds stay met. The Position group only tells where the joint is, as for pelvis and hip, because moving one joint moves the whole figure. A note under the hint says that the holds are kept, with "Let go" beside it, which gives them up and sets the figure down on the floor; "Reset pose" brings them back. What turning and moving the whole figure cannot meet keeps the least-squares difference, as in the pipeline: four points on the floor stay there while both sides bend alike (both elbows of the plank), but not when one side does (one elbow bent 60° leaves them up to 3 cm off, where a body would lift a foot). Holds cannot be changed in the viewer.
- On a short window the joint's panel scrolls inside itself under the joint's name; moving a handle on the figure brings Position into view.

## Visual rules

- Red (`--accent`, the same colour as the highlight on the figure) means "highlighted" and nothing else; blue (`--stretched`) means "stretched"; the warm ramp (`--drives`, `--assists`, `--holds`) means "in use". What is selected in the interface is ink (dark in the light theme, light in the dark one); everything else is a neutral grey. Colours in `src/app.css` are only ever the custom properties.
- Type: IBM Plex Sans in three weights, bundled, at 13 px for text and controls, 12 px for secondary lines and 11 px for tab labels and the credit. Latin names are italic. Numbers that change are tabular.
- Controls: quiet grey fills without borders in the panel, bars in the surface colour with a soft shadow over the figure. One kind of each: button, icon button, segmented choice, slider, checkbox, switch, row.
- No transitions or animated UI. Hover, focus and pressed states change at once.
- The canvas ends at the panel, so the figure is centred in the free area.
- Every label is translated. Pose and clip names come from tables in `src/i18n.ts`; a new pose or clip shows its ID in words until it is added there.
- Click targets are at least 24 px.

## Code

`src/engine/` is plain three.js: model, palette, roles, view, panes, backdrop, rig, solver, position, stretch, holds, picking. The `Viewer` holds one figure and one picker per model and draws the one the variant names, or both in the comparison. `src/look.ts` holds the theme and scene choices and their storage. The `Viewer` class in `src/state.svelte.ts` holds the state and applies every action to the figure at once; the Svelte components in `src/ui/` read and change it, and `src/app.css` styles them. Icons are Lucide (`@lucide/svelte`), the typeface comes from `@fontsource/ibm-plex-sans`; both are bundled, nothing is fetched from another site, and the build carries their licences.

`window.hmr` (`src/api.ts`) is the interface for the checks in `tools/`; the verification shots render with the interface hidden and must stay pixel-identical when only the interface changes. `node tools/viewer-ui-shots.mjs` saves the interface in its main states, in both themes and at four window widths (1440, 900, 640 and 390 px: every label, the closed-up bar, the model names as icons, two rows), for review by eye; the Compare scenes include a joint being dragged, and In use and Stretched are shown on a pose with data, on one without, and in Compare. `node tools/viewer-shots.mjs` renders the shots of `build/verify/shots.json` for both models (those under `lite` on the lighter one, switched with `hmr.setVariant`).
