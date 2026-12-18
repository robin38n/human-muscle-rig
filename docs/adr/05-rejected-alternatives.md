# 5. Rejected alternatives

| Alternative | Why not |
|---|---|
| Z-Anatomy and its derivatives | CC BY-SA 4.0 with NonCommercial parts |
| MakeHuman skin with painted muscle regions | no real or deep muscles, no bones |
| SMPL family, MyoSkeleton, Mixamo, DAZ | non-commercial or not redistributable |
| Visible Human segmentations | partial body, raw scan surfaces |
| Blender's USD and glTF exporters | one action per USD export, rest pose from the current pose, not byte-stable |
| glTF→USDZ converters | lose joint names or skinning, or are unmaintained |
| a glTF loader on iOS (GLTFKit2) | single maintainer, binary dependency, no morph targets |
| one mesh or material per muscle | about 150 draw calls per frame |
| vertex colours or custom shaders for highlights | unreliable in RealityKit; per-engine code |
| Draco | heavier decoder, no animation compression |
| corrective blend shapes | [ADR 9](09-shoulder-weights-and-body.md) |
