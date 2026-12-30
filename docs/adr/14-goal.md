# 14. The goal is a body to pose, not a catalogue of movements

Accepted 2026-11-24. Superseded by [ADR 65](65-only-the-full-model-is-judged.md).

The owner wants an open body model for any program that shows movements and poses. Without a stated goal, work drifts toward collecting movements.

**Decision.**
- The product is a fully riggable figure. Users define poses by its parameters.
- The parameters are the interface: joint rotations within limits, holds and equipment. They count for more than any pose in the files.
- Examples show and test a function.- What a user can set must hold within the limits. What fails broadly is fixed. Single odd results of dragging get no effort.
- Both models keep every function and check while there is a lighter one ([ADR 13.1](13.1-lighter-model-is-one-surface.md)).
- A stranger can use the model from the release files and docs alone.
- Priorities are sound anatomy within a soft margin, clarity, simplicity and fast feedback. No change may slow the pipeline.

**Rejected.**
- More example poses, clips and props: the app chooses which movements it shows.
- Data for each exercise: it belongs to the app.

**Consequences.** Shapes and volumes follow the model, not exact measurements of a person.
