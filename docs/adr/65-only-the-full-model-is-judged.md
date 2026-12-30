# 65. The goal is a body to pose, and only the full model is judged

Accepted 2026-12-30

[ADR 14](14-goal.md) kept every check on both models and let no change slow the pipeline. The lighter model is no longer developed, and the full one grows.

**Decision.**
- The product is a fully riggable figure. Users define poses by its parameters: joint rotations within limits, holds and equipment.
- Examples show and test a function.
- What a user can set holds within the limits. Broad failures are fixed, single odd results are not.
- A stranger can use the model from the release files and docs alone.
- Priorities are sound anatomy, clarity, simplicity and fast feedback.
- A build may take longer for more work, never for the same work.
- The lighter model ([ADR 13.1](13.1-lighter-model-is-one-surface.md)) is built until it ends. Its budget and closed surface are checked, because checks of the full model use that surface.

**Rejected.**
- More examples: the app chooses its movements.
- Data for each exercise: it belongs to the app.
- A time limit for builds: other programs move it.

**Consequences.** A fault in the lighter model can reach a release.
