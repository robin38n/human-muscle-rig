# Using the model in an app

Everything an app needs is in the release files; the numbers and names below come from `human-muscle-rig.json`, which is the contract (schema: [`schema/metadata.schema.json`](../schema/metadata.schema.json)).

Status of each recipe: **verified** means the repo's checks run it on every build (three.js in headless Chromium, RealityKit on macOS). Nothing has been run on a physical iPhone or Android device yet.

## The files

| File | Use |
|---|---|
| `human-muscle-rig.glb` | Master glTF: float32, no extensions. Loads everywhere. |
| `human-muscle-rig.meshopt.glb` | Same model, quantised and meshopt-compressed (needs `EXT_meshopt_compression` and `KHR_mesh_quantization`). Web and Android. |
| `human-muscle-rig.usdz` | RealityKit and AR Quick Look. All clips on one timeline. |
| `clips/<clip>.usdz` | One clip each (skeleton, animation, one invisible triangle). Play it on the main figure. |
| `human-muscle-rig.json` | Structures, groups, joints, clips, poses, palette layout. |
| `palette.png` | The default palette, for reference. |
| `NOTICE.md` | Attribution you must show. |

Metres, +Y up, +Z is the figure's front, +X its left. The rest pose stands upright; joint rest rotations are the identity, so joint axes are the model axes.

## Layers and structures

The mesh has one part per layer, in the order of `layers[].index`: `muscles`, `bones`, `connective` (and `shell` once the full body exists). Each layer has its own material; all materials sample the same palette texture.

Every highlightable structure is listed in `structures[]` with a stable `id`, its palette `cell`, `side`, `group` and names in Latin, English and German. `groups[]` collects structures under training terms (`abs`, `lats`, …) and maps terms of free-exercise-db and react-native-body-highlighter onto them.

## Highlighting: rewrite the palette

Each vertex's texture coordinate points into the palette: `u` selects the structure's cell, `v` a baked shade (ambient occlusion plus a darker line where two muscles meet). You never touch the mesh. To recolour a structure, rewrite its cell in the texture.

Layout (`palette` in the metadata): `cells` (512) cells side by side, each `cellPixels` (4) wide, `rows` (8) rows high, so 2048×8 pixels. Row 0 is the top row of the image and the darkest:

```
factor(row) = shadeMin + (1 - shadeMin) * row / (rows - 1)
pixel(row, cell) = cellColor * factor(row)
```

A cell's default colour is the `defaultColor` of the layer whose `cells` range contains it. Sample the texture with **linear filtering and no mipmaps**; four-pixel cells make that exact along `u`, and `v` has to interpolate.

### three.js (verified)

```js
const { cells, cellPixels, rows, width, height, shadeMin } = meta.palette;
const data = new Uint8Array(width * height * 4);
const palette = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
palette.colorSpace = THREE.SRGBColorSpace;
palette.flipY = false;
palette.minFilter = palette.magFilter = THREE.LinearFilter;
palette.generateMipmaps = false;

function paint(cell, [r, g, b], alpha = 255, floor = shadeMin) {
  for (let row = 0; row < rows; row++) {
    const f = floor + (1 - floor) * (row / (rows - 1));
    for (let p = 0; p < cellPixels; p++) {
      const i = (row * width + cell * cellPixels + p) * 4;
      data.set([Math.round(r * f), Math.round(g * f), Math.round(b * f), alpha], i);
    }
  }
  palette.needsUpdate = true;
}
// paint every cell with its layer's defaultColor once, assign `palette` as `map` of all layer materials,
// then: paint(structure.cell, [214, 48, 38]) to highlight.
```

`GLTFLoader` turns the layers into `SkinnedMesh` children in `layers[].index` order; set `frustumCulled = false` on them. The compressed file needs `loader.setMeshoptDecoder(MeshoptDecoder)`. The complete viewer is in [`viewer/`](../viewer).

### RealityKit (verified on macOS 27; iOS 18+ APIs)

```swift
let root = try await Entity(contentsOf: usdzURL)
let rig = root.findEntity(named: "Rig") as! ModelEntity      // one ModelEntity, one material per layer
var model = rig.model!

let texture = try await TextureResource(image: paletteImage,  // CGImage built with the formula above, sRGB
                                        options: .init(semantic: .color, mipmapsMode: .none))
let sampler = MTLSamplerDescriptor()
sampler.minFilter = .linear; sampler.magFilter = .linear; sampler.mipFilter = .notMipmapped
sampler.sAddressMode = .clampToEdge; sampler.tAddressMode = .clampToEdge

for i in model.materials.indices {                             // index == layers[].index
    var material = model.materials[i] as! PhysicallyBasedMaterial
    material.baseColor = .init(tint: .white, texture: .init(texture, sampler: .init(sampler)))
    model.materials[i] = material
}
rig.model = model
```

Rebuild the `CGImage` and assign a new texture when the highlight changes; the texture is 64 kB.

## Display modes

| Mode | What it shows | three.js | RealityKit |
|---|---|---|---|
| normal | everything opaque | default materials | `blending = .opaque` |
| x-ray | muscles, connective and shell translucent over opaque bones | translucent material after a depth pre-pass of the same mesh (see `viewer/model.js`) | `blending = .transparent(opacity: .init(scale: 0.22))` on the soft layers |
| isolate | only chosen soft-tissue structures, on the bones | palette alpha 0 for the other cells, `alphaTest: 0.5` | separate mask texture, see below |

In isolate mode paint the visible cells with `palette.isolateShadeMin` as the shade floor: their baked shading came from neighbours that are now hidden and would be too dark.

RealityKit's cutout needs its own opacity texture. Alpha in the base-colour texture does not work (everything is discarded), and neither does using the palette as the opacity texture:

```swift
// mask: same 2048x8 layout, white for visible cells, black for hidden ones, no alpha
let mask = try await TextureResource(image: maskImage, options: .init(semantic: .raw, mipmapsMode: .none))
material.blending = .transparent(opacity: .init(scale: 1.0, texture: .init(mask, sampler: .init(sampler))))
material.opacityThreshold = 0.5
```

Deep muscles are hidden under superficial ones in normal mode and only faint in x-ray; show them with isolate.

## Animation

Clips are listed in `clips[]`. Every clip keys every joint, so playing one never depends on what ran before.

**glTF runtimes:** one animation per clip, named like the clip, 30 fps, linear.

**RealityKit, per-clip files (verified):**

```swift
let carrier = try await Entity(contentsOf: clipURL)            // clips/crunch.usdz
let source = carrier.findEntity(named: "Rig")!
let clip = source.availableAnimations.first { $0.definition is SampledAnimation<JointTransforms> }!
rig.playAnimation(clip.repeat(), transitionDuration: 0.3)
```

**RealityKit, single file (verified):** the main USDZ holds all clips on one timeline; frame 0 is the rest pose. Slice with the clip's `usdStart` and `usdEnd`:

```swift
let timeline = rig.availableAnimations.first { $0.definition is SampledAnimation<JointTransforms> }!
let view = AnimationView(source: timeline.definition, name: clip.name, bindTarget: nil, blendLayer: 0,
                         repeatMode: .none, fillMode: [], trimStart: clip.usdStart, trimEnd: clip.usdEnd,
                         trimDuration: nil, offset: 0, delay: 0, speed: 1)
rig.playAnimation(try AnimationResource.generate(with: view))
```

Two things to know, both found by the checker:

- Play animations on the `Rig` entity. The "global scene animation" that the file's root entity exposes did not move the joints in the offscreen renderer.
- After `stop()`, the pose is released only on the next update; set a rest pose after that, not before.

**Posing without clips (verified):** `poses` in the metadata holds joint rotations as quaternions `[x, y, z, w]`. Assign them to `rig.jointTransforms[i].rotation` (order of `joints[]`) or to the glTF joint nodes. `dof` gives the axis of each named rotation if you want to compute your own: a positive angle about `dof.flexion` bends forward.

## Android (not tested)

From the Filament documentation, not yet run: `gltfio` loads both GLB files (meshopt since 1.28.2), supports four influences and up to 255 joints, and lets you replace the palette with `MaterialInstance.setParameter("baseColorMap", texture, sampler)` using a `Texture` you create and update yourself. glTF `MASK` maps to a cutout material for isolate; x-ray needs a blended material with `setTransparencyMode(TWO_PASSES_ONE_SIDE)`.

## Attribution

Show the credit from `NOTICE.md` where your app lists its licences. The same text is in `asset.extras.attribution` of the GLB and in the USD layer metadata.

## Versions

The release version follows SemVer on this contract. Major: a structure ID, joint name, the rest pose or the palette layout changed. Minor: structures, joints or clips were added. Patch: mesh, weights or shading improved. Palette cells are never renumbered. Pin a version and check the files against `SHA256SUMS`.
