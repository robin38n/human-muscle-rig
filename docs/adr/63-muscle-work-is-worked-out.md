# 63. How hard muscles work is worked out from the pose

Accepted 2026-12-29. Superseded by [ADR 64](64-muscle-work-is-physics.md).

An app had to say which muscles work ([ADR 11](11-roles-and-stretch.md)). For a pose just made nobody can.

**Decision.**
- The model works it out from the body's weight, what it touches and how it moves.
- One method serves all. No rule names a movement.
- The work is a share of what the muscle can do, alike in every pose.
- Pipeline and viewer compute it alike. The rule that only the pipeline computes gravity ends ([ADR 21](21-viewer-poses-by-the-same-rules.md)).
- An app's own roles count before it. A motion file keeps them beside its poses and clips.
- One table of lines gives work and stretch, without a jump in length.
- A stretch counts beyond the lengths at rest and in a relaxed stance.
- The colours stay distinct, also with red-green colour blindness.

**Rejected.**
- Lists for each movement: a new pose has none.
- Electromyography: few studies share one scale.
- Lines from the mesh: it does not show where a tendon is held.

**Consequences.** A load in the hands is not counted. A muscle that only steadies a joint shows too little.
