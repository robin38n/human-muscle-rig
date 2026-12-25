# Patches and the lighter model

Patches are for every app that highlights deep muscles in the normal view; the lighter model is for an app that already uses it.

## Patches

A deep structure under others never shows in the normal view. A patch gives it a place: a cell of its own on the faces of a covering structure, where the deep one lies close beneath. `patches[]` lists `{cell, covering, deep, variants}` (ids with their side). Where the sartorius covers the iliacus and the psoas major:

```json
"patches": [{"cell": 336, "covering": "sartorius_r", "deep": ["iliacus_r", "psoas_major_r"], "variants": ["full", "lite"]}]
```

Where several deep structures lie beneath, a patch lists them all: cell 378 on the external oblique covers the iliopsoas and the internal oblique and transversus abdominis together.

A patch cell lies in the cell range of its covering structure's layer, so an app that ignores `patches` paints it in that layer's default colour and the figure looks as before. Its highlights do not: a highlighted covering structure leaves its patch spots in the default colour. Apps that highlight adopt this rule when they paint the palette, on both models. In the normal view a patch cell takes the first that applies:

1. the highlight, if the covering structure's cell or the cell of any `deep` structure is highlighted;
2. the strongest role among the covering and the `deep` structures, in the order drives, assists, holds, stretched (the stronger role wins; see [Roles](roles-and-stretch.md#roles)), at the highest intensity of that role among them;
3. otherwise the covering structure's own paint, colour and alpha.

In isolate and x-ray (full model only) it copies the covering cell: it shows whatever the covering cell shows, so the deep structure shows itself there. `surface` stays as it is. With the patch above, highlighting `iliacus_r` paints its own cell and cell 336; highlighting `sartorius_r` paints its cell and cell 336; with `iliacus_r` driving and `psoas_major_r` holding, cell 336 takes the colour of `drives`; with nothing chosen it is the sartorius's colour.

```js
const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
for (const patch of meta.patches ?? []) {
  const cells = [patch.covering, ...patch.deep].map((id) => cellOf.get(id));
  const cover = paint[cells[0]]; // colour and alpha of the covering cell
  if (mode !== "normal") paint[patch.cell] = cover; // isolate, x-ray
  else if (cells.some((c) => highlighted.has(c))) paint[patch.cell] = highlight;
  else paint[patch.cell] = strongestRole(cells) ?? cover; // the strongest of drives, assists, holds, stretched, at its highest intensity
}
```

In RealityKit's cutout masks ([Display modes](display.md#display-modes)) a patch cell is hidden and shown with its covering cell. A patch lists the `variants` it applies on; a cell that one model does not use is harmless there, because the palette is shared. `viewer/src/engine/palette.ts` and `tools/rkcheck/Sources/Palette.swift` implement the rule.

## The lighter model

It ends with 1.x: the full model is not that large, and developing both is redundant work. Releases from 2.0.0 on leave its files and `variants.lite` out. Build new work on the full model; its patches stay.

A second model beside the full one, for devices that draw the full one slowly: the outer surface of the body as one closed surface in one part (a fraction of the full model's triangles, one draw call), each face carrying the cell of the structure beneath it, so highlighting works as before. Skeleton, joints, rest pose, clips, poses, groups, setups, palette layout and cells are the full model's, so skinning, posing, holds, roles and the stretch run unchanged on either. A spot that a pose opens shows the structure in front of it, never a plain core colour or a hole.

`human-muscle-rig.lite.glb`, `.lite.meshopt.glb` and `.lite.usdz` sit beside the full files and embed the same clips; `.lite.noclips.usdz` holds the same model without them. The clip files (skeleton only, and the compact files), the palette image, the setup files and the notice serve both models. In `human-muscle-rig.json`, top-level `files` and `layers` stay the full model's; `variants.lite` describes the other:

```json
"variants": {"lite": {
  "files": {"glb": "human-muscle-rig.lite.glb", "glbMeshopt": "human-muscle-rig.lite.meshopt.glb", "usdz": "human-muscle-rig.lite.usdz",
            "usdzNoClips": "human-muscle-rig.lite.noclips.usdz"},
  "layers": [{"id": "body", "index": 0, "usdPrim": "/Figure/Rig/Body"}],
  "modes": ["normal"], "doubleSided": true}}
```

**Without the timeline** (`variants.lite.files.usdzNoClips`): the same prims, mesh, skin weights, materials, palette image and rest pose, the skeleton's own rest transforms in place of frame 0 of the timeline, and nothing that depends on the examples. An app that plays its own motion (the compact clip files, a motion file, keys of its own) loads it in place of the file with the timeline: `rig.availableAnimations` lists no joint animation, `jointTransforms` starts at the rest pose, and what the app sets on the joints draws as it does on the other file.

A structure may carry `variants`, the models on which it has surface of its own: `["full", "lite"]`, `["full"]` for deep muscles that never reach the lighter surface, `["lite"]` for the lighter model's hands and feet (smooth forms with separate fingers, layer `shell`, cells 485 to 488). Without it, a structure is on both. `triangles` stays the full model's count. What a structure shows through the surface of others is in `patches`; with neither surface nor patch on the model you loaded it shows nothing there. Default colours work as before: the `defaultColor` of the full model's layer whose `cells` range contains the cell. The lighter model's one layer has no cell range of its own.

**Modes and material.** Normal view only (`modes`): the surface is closed with nothing behind it, so alpha would cut holes into it, and there is no isolate and no x-ray. An app that wants focus paints the other cells lighter. The material is double-sided (glTF `doubleSided`, USD `doubleSided`), so a fold in a deep bend shows its own colour instead of a gap. An app that replaces the material keeps it double-sided: in three.js `side: THREE.DoubleSide`, and in RealityKit the new material's `faceCulling` is set to none. RealityKit loads the file's `doubleSided` as back-face culling, so every app sets `faceCulling` to none on the lighter model, whether it replaces the material or only recolours it.
