# Compare

The third choice of the model switch splits the stage in two: the full model on the left, the lighter one on the right. Everything is shared, so that the two differ only in the model:

- **One state.** Grounding, taking a pose over and the holds follow the full model, which is `variant` while Compare is on.
- **One camera.** A half is narrower than the stage was, so entering Compare backs the camera off when a wide pose would be cut (`View.fitBack`), and so does a change of the panes' layout at a narrow stage. It does so only where the figure and equipment were whole in view before the change (the single stage entering Compare, the panes as they were when they change layout): a visitor who zoomed into a detail, the feet or a shoulder, to compare it on both models has chosen to cut the figure, and both halves keep the close-up at the same scale. "Reset view" still frames the figure for the whole stage.
- **Selecting.** Marking points in the Debug tab works in either half.
- **Joints.** The selected handle and its name show on both halves; the name under the pointer in its own half.
- **Modes.** The lighter model has the solid view only, so Compare has it too.
- **Narrow stages.** The halves stay side by side down to 320 px of stage width, because a figure is taller than wide and a half of the width at the full height shows it larger than the full width at half the height. Below 320 px they stack, the full model on top (`STACK_BELOW` in `src/engine/panes.ts`).
- **Not a shot.** Compare is a mode of the interface: the verification shots render one model at a time and are untouched.
