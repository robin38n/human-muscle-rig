# 3. Research findings

- The BodyParts3D licence page has said CC BY 4.0 since 2025-02-27, and the files of both releases used carry no other terms ([sources.md](../sources.md)). Z-Anatomy is CC BY-SA 4.0 with NonCommercial parts; no project looked at ships permissively licensed rigged muscles; MakeHuman is CC0 without muscles or skeleton.
- The 4.0 meshes are closed once duplicates are welded; the musculoskeletal subset has 3.05 M triangles, so heavy simplification is needed.
- RealityKit loads no glTF on iOS. A USDZ authored with `usd-core` passes `usdchecker --arkit` and plays in RealityKit with skeleton, skinning and animation: one animation per file, sliced from one timeline or posed by `jointTransforms`, played on the rig entity. Blender's exporters are not byte-stable.
- Design for at most 4 influences, 254 joints (Filament), about 100k triangles on a phone, and no vertex colours in RealityKit.

![Three renderers](../img/three-renderers.jpg)
*The same shots from the reference renderer, the GLB in three.js and the USDZ in RealityKit.*
