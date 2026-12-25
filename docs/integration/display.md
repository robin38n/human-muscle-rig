# Highlighting, camera and display modes

For an app that does more than recolour single muscles: how structures are listed, how the palette is laid out, how near the camera may go, and the materials of isolate and x-ray.

## Structures and groups

The mesh has one part per layer, in the order of `layers[].index`: `muscles`, `bones`, `connective` (tendons, fasciae, cartilages, larynx) and `shell` (the smooth head; on the lighter model head, hands and feet as smooth forms). What makes a face lies in files of its own ([Skin and face](skin-and-face.md)), and so do skin and fat. The complete files have the same four layers, there with the face in place of the smooth head, and then `fat`, `skin` and `hair` (`complete.layers`). Each layer has its own material; all materials sample the same palette texture.

This describes the full model; the lighter one has one part, `Body`, and shares everything else ([The lighter model](lighter-model-and-patches.md)).

Every highlightable structure is listed in `structures[]` with a stable `id`, its `layer`, its palette `cell`, `side`, `group` and names in Latin, English and German. Paired structures exist as `<base>_r` and `<base>_l`; `mirror` names the twin. A structure of the layers `fat`, `skin` and `hair` lies in the cover's files, one with `part` in the face's, any other in the figure's.

`groups[]` collects structures under training terms (`abs`, `lats`, …) and maps terms of free-exercise-db and react-native-body-highlighter onto them. A structure has one `group` of its own, but a group's `structures` list can hold more: gluteus medius is a glute and also listed under `hip_abductors`. Highlight a group by painting every cell in its list. `region` (`upper_body`, `core`, `lower_body`, `whole_body`) is there for sorting a muscle list.

Some muscles lie directly under a fascia and would never show in the normal view: the lumbar erector spinae under the thoracolumbar fascia is one. Such a structure lists that fascia in `surface`. In the normal view, paint the `surface` cells together with the structure, so "lower back" lights up where people expect it. In x-ray and isolate, paint only the structure itself.

## The palette

Each vertex's texture coordinate points into the palette: `u` selects the structure's cell, `v` a baked shade (ambient occlusion plus a darker line where two muscles meet). You never touch the mesh. To recolour a structure, rewrite its cell in the texture.

Layout (`palette` in the metadata): `cells` (512) cells side by side, each `cellPixels` (4) wide, `rows` (8) rows high, so 2048×8 pixels. Row 0 is the top row of the image and the darkest:

```
factor(row) = shadeMin + (1 - shadeMin) * row / (rows - 1)
pixel(row, cell) = cellColor * factor(row)
```

A cell's default colour is the `defaultColor` of its structure where that has one (the parts of the eye, lips, brows, lashes, scalp and nails), else that of the layer whose `cells` range, or one of whose `moreCells` ranges, contains it. Sample the texture with **linear filtering and no mipmaps**; four-pixel cells make that exact along `u`, and `v` has to interpolate.

The samples for three.js and RealityKit are in [the guide](../INTEGRATION.md#highlight-a-muscle).

**Skin, hair and eyes** have shades of their own, which an app that shows no skin can pass over. A structure's `shadeMin` stands by channel in the place of the palette's, and with `fades` its colour is full at the share `from` of the rows and passes into that of the structure `into` at the last one, so that lips, brows and hair end softly in the skin. Highlighted, a structure goes by the formula above.

```
s = row / (rows - 1);  from = 1 without fades
pixel(row, cell) = cellColor * (shadeMin + (1 - shadeMin) * min(s / from, 1))
pixel(row, cell) += (intoColor - pixel(row, cell)) * max(s - from, 0) / (1 - from)
```

## Camera

Where an app lets its user turn and zoom the figure, the release is reviewed over this range (`pipeline closeups`, [ADR 23](../adr/23-app-views-closeups-and-outline-cuts.md)), and outside it nobody has looked:

| | Closest | Farthest |
|---|---|---|
| Height of the view at the point the camera orbits | 0.9 m, about half the figure | 2.4 m, the whole figure with its arms overhead |
| Distance at a vertical field of view of 35° (the web viewer) | 1.43 m | 3.81 m |
| Distance at 60° (RealityKit's default `PerspectiveCameraComponent`) | 0.78 m | 2.08 m |

Any azimuth; elevations from −15° (from below) to +60° (from above). The distance for another field of view is `height / (2 * tan(fov / 2))`. The review aims the closest view at the upper and at the lower half of the posed figure, so an app may let the point it orbits move over the figure.

- At 60° the closest distance lies within the figure's reach: an outstretched hand or a lying figure comes within a few millimetres of the camera, or passes behind it. Keep the camera outside the posed figure's bounds: its distance from the point it orbits at least the bounds' radius round that point and the near plane. Or narrow the field of view (at 35° the same view keeps the camera 1.43 m away).
- With a floor, keep the camera above it: aimed low at a lying figure, −15° puts it under the floor.
- A view closer than 0.9 m shows the triangles: outlines between colours are smooth lines on both models, and the full model's hands and feet are bones and tendons.

## Display modes

| Mode | What it shows | three.js | RealityKit |
|---|---|---|---|
| normal | everything opaque | default materials | `blending = .opaque` |
| isolate | only the chosen soft-tissue structures, on the bones | palette alpha 0 for the other cells, `alphaTest: 0.5` | separate mask texture, see below |
| x-ray | the chosen structures solid, all other soft tissue as a translucent veil over the bones | isolate, plus the soft layers once more, translucent | isolate, plus a second instance of the figure, translucent |

Deep muscles are hidden under superficial ones in the normal view; x-ray and isolate show them, and in the normal view their patches show where they lie under the surface of others ([Patches](lighter-model-and-patches.md#patches)). The lighter model has the normal mode only. With nothing chosen, x-ray shows the bones through the veil.

In isolate and x-ray, paint the chosen cells with `palette.isolateShadeMin` as the shade floor: their baked shading came from neighbours that are now hidden and would be too dark.

**three.js.** The viewer keeps two palette textures: the one above, whose alpha cuts out everything that is not chosen, and a copy with alpha 255 throughout for the veil. Each soft layer gets a second `SkinnedMesh` on the same geometry and skeleton, drawn after a depth-only pass of itself with `transparent: true, opacity: 0.22, depthWrite: false`, so the veil never blends with itself (see [`viewer/src/engine/model.ts`](../../viewer/src/engine/model.ts)).

**RealityKit, isolate.** The cutout needs its own opacity texture. Alpha in the base-colour texture does not work (everything is discarded), and neither does using the palette as the opacity texture:

```swift
// mask: same 2048x8 layout, white for visible cells, black for hidden ones, no alpha
let mask = try await TextureResource(image: maskImage, options: .init(semantic: .raw, mipmapsMode: .none))
material.blending = .transparent(opacity: .init(scale: 1.0, texture: .init(mask, sampler: .init(sampler))))
material.opacityThreshold = 0.5
```

**RealityKit, x-ray.** Give the figure the isolate materials and add a second instance as the veil. One instance cannot do both: a blended material does not sort its own triangles, and a solid muscle inside a translucent layer mostly disappears.

```swift
let veil = rig.clone(recursive: false)                         // shares the mesh
rig.parent!.addChild(veil)
var veilModel = veil.model!
for i in veilModel.materials.indices {
    var material = veilModel.materials[i] as! PhysicallyBasedMaterial
    if i == bonesIndex {                                       // the figure itself draws the bones
        material.blending = .transparent(opacity: .init(scale: 0))
        material.opacityThreshold = 0.5
    } else {                                                   // veilMask: black for the chosen cells, white elsewhere
        material.blending = .transparent(opacity: .init(scale: 0.22, texture: .init(veilMask, sampler: .init(sampler))))
        material.opacityThreshold = nil
    }
    veilModel.materials[i] = material
}
veil.model = veilModel
// every frame, or whenever the pose changes:
veil.jointTransforms = rig.jointTransforms
```
