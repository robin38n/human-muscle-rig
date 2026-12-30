# 64. How hard muscles work is worked out as physics

Accepted 2026-12-30

[ADR 63](63-muscle-work-is-worked-out.md) gave a muscle one strength in every pose and left out what the body carries. Measured forces depend on both.

**Decision.**
- The model works it out from the body's weight, what it touches and carries, and how it moves.
- No rule names a movement.
- The work is a share of what the muscle can do at that length and speed.
- Bones, ligaments and stretched tissue carry no more than was measured.
- A muscle counts by its volume, however many parts it has.
- Measured forces and torques judge the method, not lists of trained muscles.
- Pipeline and viewer compute it alike.
- An app's own roles count before it.
- One table of lines gives work and stretch, without a jump in length.
- A stretch counts beyond the lengths at rest and in a relaxed stance.
- The colours stay distinct, also with red-green colour blindness.

**Rejected.**
- Lists for each movement: a new pose has none.
- Fitting to electromyography: few studies share one scale.

**Consequences.** A muscle without a measured course keeps one strength.
