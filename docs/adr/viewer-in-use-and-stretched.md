# In use and Stretched

- Two toggle buttons of the rail, on together or alone; they follow every pose, clip frame and own pose, and apply in every tab and in both models.
- **In use** paints the muscles the pose or clip uses, the example data of the metadata (`use`, [ADR 11](11-roles-and-stretch.md)). A pose or clip without data paints nothing and says so in the legend.
- **Stretched** paints in blue the muscles and tendons that the pose shown lengthens to at least `stretch.threshold` times their rest length (`src/engine/stretch.ts`, the same as the pipeline).
- **Legend.** While either switch is on, a small panel on the stage, clear of the button for full screen, shows a ramp for each role the data uses and for the stretch, light to dark, and one line on how to read them ("Light: little, dark: hard."). It holds no control.
- The highlight wins where both apply, and a structure with several roles shows the first of drives, assists, holds, stretched.
- Tests (`src/engine/roles.test.ts`) keep the full colours apart from each other, every colour from light to full apart from the highlight, the muscle grey and the pale layers, and stretched apart from the activation, for full colour vision and both kinds of red-green colour blindness.
