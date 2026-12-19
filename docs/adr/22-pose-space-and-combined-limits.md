# 22. Pose space and combined limits

`pipeline space` (`pipeline/space.py`) measures where the surface fails over the rotations a user can set; it ordered [ADR 14](14-goal-and-known-gaps.md) item 8 and found INTEGRATION's combined limits.

- **A share is one limb's:** whole-body shares add, so two arms and two legs at their worst corners fail a pose each passes alone.
- **The map:** the leg fails in 0 % of its box at `easy`, 1.2 % at `limit` (adductor brevis, [ADR 31](31-knee-fold-hip-crease-and-hip-internal-rotation.md)); the arm in 2.3 % and 18.3 % of what a body reaches (coracobrachialis, the deltoids, [ADR 29](29-shoulder-range-wrap-abduction-extension.md), [ADR 35](35-shoulder-range-corners.md)); the trunk's own surface holds; the lighter model's shoulder 2.8 % and 10.4 %. Measured with the limits before [ADR 36](36-limits-by-what-shows.md) and not run again.
- **Combined limits** (INTEGRATION's table): the blade's own upward turn plus the rhythm's within about 60° (under a hanging arm the rig keeps the arm's direction and slides it against the flank); flexion and abduction not both past 90° (they twist the arm; the general form is a bound on that twist); limbs in the trunk, which a body stops by contact. The shin's rotation with a straight knee passes.
- **Open:** fingers and thumb; whole poses of several limbs; a rule for what a body reaches.
