# 11. Which muscles work is given, what stretches is computed

Accepted 2026-11-15. Superseded by [ADR 63](63-muscle-work-is-worked-out.md).

An app must show which muscles an exercise works, how hard and when, and which ones a pose stretches.

**Decision.**
- Muscles have roles: drives, assists, holds, stretched. A figure shows several roles at once, a structure shows one.
- The app says which muscles work, as a pose cannot tell. The example values are estimates, not measurements.
- The stretch of a pose is computed from paths over the bones. A path bends round a joint without a jump in length.
- A structure counts as stretched only when it is longer than at rest and longer than in a relaxed stance.
- The effort over a clip is kept beside it in the motion file, and belongs to exactly that movement.
- Role colours stay distinct, also with red-green colour blindness.

**Rejected.**
- Intensities from electromyography: few studies give one scale for several muscles, and none says when one works.
- Stretch measured against the rest pose alone: standing would already stretch a muscle.

**Consequences.** Paths are lines, so wide and long muscles read less than their most stretched part.