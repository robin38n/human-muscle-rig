# 69. The outer hamstring runs over the bent knee on a joint of its own

Accepted 2026-12-31

The outer hamstring ends on the head of the fibula, behind the axis of the knee. In a body its tendon runs straight to that end when the knee bends.

**Decision.**
- A joint rides on the head of the fibula and keeps the direction of the thigh. The riding joints of the shoulder work the same way ([ADR 9](09-shoulder-girdle.md)).
- The outer hamstring hands over to it above the knee, so the tendon stays straight.
- It stands at the end of the list of joints, so the others keep their numbers.

**Rejected.**
- Weights on the thigh and the shin alone: the tendon runs round the knee in a hook or a sharp corner.
- A fallback for frames made for an older skeleton: the app would need the rule of the riding joints for it as well.
- A riding joint at the elbow too: weights alone are good enough there.

**Consequences.** Motion baked before has to be baked again. The muscle cannot thicken as it gets shorter, so it loses volume in a deep bend.
