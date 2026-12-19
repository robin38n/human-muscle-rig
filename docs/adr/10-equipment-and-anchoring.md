# 10. Equipment and anchoring

- **Setups** (`rig/motion/setups.yaml`) are shipped as files of their own ([ADR 24](24-files-for-an-app-bundle.md)). Baked into the figure, all clips' props would show at once, the RealityKit one-model check would fail and the picker would hit them. Props stand still, except rings, which move and turn with the hands that hold them ([ADR 40](40-rings-and-a-band.md)).
- **Anchors** are in `rig/anchors.yaml`; more in [ADR 12](12-pivoting-on-hands-and-feet.md), [ADR 28](28-skin-anchors-and-limb-on-limb-holds.md), [ADR 30](30-hands-on-a-bar.md).
- **Placement:** the root translation is the least-squares fit of the held anchors to their targets (`pose.placement`); where a hold stays unmet the root turns too ([ADR 12](12-pivoting-on-hands-and-feet.md)); directions no hold fixes keep the previous frame's. Baked, so every runtime plays the same. Without holds, the lowest of every third vertex goes on the floor.
- **"Anchors and props"** reads the clips back from the GLB and holds from the metadata, so it judges what an app gets, at every vertex (`HOLD_LIMITS`, [ADR 4.6](04.6-verification.md)), and from the prop's side as well ([ADR 42](42-body-equipment-contact-measured-through-the-body.md)); a hand must lie within the prop's extent, and an ending hold must be met where the next begins.
- **`hop` and `lift`** do not combine with holds ([ADR 14](14-goal-and-known-gaps.md) "Not pursued").
- **The chin-up** (`pullup_bar`: a bar 28 mm thick at 2.30 m):
  - the knuckle line lies 24° off square to the forearm, so the wrists bend to the thumb and the arms come in;
  - each finger bends at three joints of its own, about its row's line turned square to the bone it moves, so it bends in its own plane (bent as one row about the knuckle line they wound round the bar like a screw; owner); `fingers_01` to `_03` are chains that give a row one angle;
  - the thumb has `thumb_03`, hinges square to its bones, and `abduction` and `rotation` at its base, so its pad faces the bar;
  - elbow and knee hand their tissue to the in-between joints after the evening out (pronator teres 0.34 → 0.49 of its volume at 140°, at the price of a sharper crease); shoulder, hip and the forearm's twist do not, as they distort more that way;
  - "limbs out of the trunk" exists because the forearms lay 19.5 mm in the chest unseen by "structures stay apart", which follows only surfaces facing at rest;
  - blade and arm slerped apart leave the keys' path (the hands slid 49 mm), so `chin_up` passes a key halfway (`pass: true`: keys between two stops share one ease on a Catmull-Rom curve of slerps). Rejected: interpolating arm with blade (it changes every clip), a stopping key (the hands halt);
  - a neutral grip passes the deformation check, but this bar would press 12 mm into it.
- **Open:** arms interpolated with their blades in every clip (the floor clips would need refitting).
