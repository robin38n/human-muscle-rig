# 70. The kneecap glides on the thigh bone on a joint of its own

Accepted 2026-12-31. Superseded by [ADR 73](73-knee-bends-about-one-axis.md).

A kneecap fixed to the shin stands off the thigh bone when the knee bends. The muscle above it then hangs over a hollow. In a body it glides over the end of the thigh bone.

**Decision.**
- A joint hangs on the thigh and takes a fixed share of the rotation of the shin, by the rule for joints in between.
- The quadriceps hands over to this joint. The tendon below the kneecap runs on to the shin.
- The joint stands at the end of the list, so the others keep their numbers.
- The lines of force stay on the joint half way through the bend.

**Rejected.**
- A share of the bend alone: when the shin turns about its own bone, the tendon stands beside the kneecap.
- Lines of force over the kneecap: in a bent knee their lever arms become much too short.

**Consequences.** Motion baked before has to be baked again. When the shin turns, the kneecap moves sideways ([ADR 16](16-shin-rotation.md)), more than in a body. In the deepest bends the tendon becomes too long.
