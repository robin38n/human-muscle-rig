# 1. Project overview

- **What:** a grey, stylised écorché with real, separately modelled muscles, bones and connective tissue, simplified and rigged by script: the source's man, and a woman carried from him ([ADR 43](43-female-body-derived-from-the-male.md)). The source has no muscles of the face but one and none of the jaw; a script lays them over its bones ([ADR 45](45-face-eyes-and-ears.md)).
- **Scope:** the base, not an exercise library: the model, its highlighting, layers and modes, roles and stretch ([ADR 11](11-roles-and-stretch.md)), the rig with its joints, limits, drivers, holds and equipment, and a few example poses and clips that show and test it ([ADR 14](14-goal-and-known-gaps.md)). The app makes exercises and their movements.
- **Source:** BodyParts3D, **CC BY 4.0**, the only permissively licensed whole-body set of individual muscles: release 4.0, and 3.0 for six muscles of the trunk that 4.0 lacks ([D1](02-founding-decisions-d1-to-d5.md)). The open rigged-muscle projects build on Z-Anatomy, which is ShareAlike.
- **Highlighting:** one palette texture, each vertex's UV on its structure's cell, so an app recolours, hides or ghosts a structure by rewriting texels. One draw call per layer and no custom shaders, on RealityKit, three.js and Filament alike.
- **Formats:** GLB and USDZ from our own writers and one intermediate model, so skeleton, joint order and animation are identical. A lighter model ships beside the full one ([ADR 13](13.1-recipe-one-closed-surface.md)).
- **Licences:** code MIT, assets CC BY 4.0, one upstream attribution line. **Name:** `human-muscle-rig` ("Open Anatomy" is taken). MakeHuman is out of the main path (no anatomy); Blender processes and renders but never exports.

![BodyParts3D preview](../img/bodyparts3d-preview.jpg)
*Preview renders of the raw 4.0 source data: front, back with the latissimus dorsi gap, and the skin surface. Contains BodyParts3D, © The Database Center for Life Science, CC BY 4.0.*
