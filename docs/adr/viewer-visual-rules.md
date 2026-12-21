# Visual rules

- Red (`--accent`, the same colour as the highlight on the figure) means "highlighted" and nothing else; blue (`--stretched`) means "stretched"; the warm ramp (`--drives`, `--assists`, `--holds`) means "in use". What is selected in the interface is ink (dark in the light theme, light in the dark one); everything else is a neutral grey. Colours in `src/styles/` are only ever the custom properties.
- Type: IBM Plex Sans in three weights, bundled, in three sizes, which are custom properties (`--text`, `--text-2`, `--text-3`): 13 px for text and controls, 12 px for secondary lines and 11 px for tab labels and the credit. Latin names are italic. Numbers that change are tabular.
- Controls: quiet grey fills without borders in the panel, the rail and what floats over the figure in the surface colour with a soft shadow. One kind of each: button, icon button, rail button, segmented choice, slider, checkbox, switch, row. The edge of an unchecked box and of an empty lamp and an off switch's track are 3:1 on the surface (`--line-control`, WCAG 1.4.11; the owner approved it).
- No transitions or animated UI. Hover, focus and pressed states change at once. The one exception, at the owner's word: the ribs of a wait's bar (Layout, "A wait"), which stand still where the system asks for less motion.
- The canvas ends at the panel, so the figure is centred in the free area.
- Every label is translated. Pose and clip names come from tables in `src/i18n.ts`; a new pose or clip shows its ID in words until it is added there.
- Click targets are at least 24 px, all of it the control's own: nothing is drawn over a part of it (the reset button of a slider reaches 3 px beyond its row, over the track below it, and lies above it).
