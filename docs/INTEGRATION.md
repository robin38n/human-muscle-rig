# Using the model in an app

Everything an app needs is in the release files; the numbers and names below come from `human-muscle-rig.json`, which is the contract (schema: [`schema/metadata.schema.json`](../schema/metadata.schema.json)).

Status of each recipe: **verified** means the repo's checks run it on every build (three.js in Node and in headless Chromium, RealityKit on macOS). Runs on a physical iPhone or Android device belong to the app's own testing.

You pose the figure by setting joint parameters: an angle for each rotation of each joint, within its limits. Set them in the viewer's Joints tab (`pnpm viewer` in a clone), save them as a motion file, check and bake the file with `uv run python -m pipeline motion my-poses.json`, and play the result in three.js or RealityKit: the baked poses and clips as JSON, and per clip a USDZ and a compact file. See Your own poses and clips, Motion files and Compact clip files. The poses and clips in the release are examples of such files, to copy; the movements are the app's own.

## The files

| File | Use |
|---|---|
| `human-muscle-rig.glb` | The figure: muscles, bones, tendons and fasciae, with a smooth head. Master glTF: float32, no extensions. Loads everywhere. |
| `human-muscle-rig.meshopt.glb` | Same model, quantised and meshopt-compressed (needs `EXT_meshopt_compression` and `KHR_mesh_quantization`). Web and Android. |
| `human-muscle-rig.usdz` | RealityKit and AR Quick Look. All clips on one timeline. |
| `human-muscle-rig.lite.glb`, `.lite.meshopt.glb`, `.lite.usdz` | The lighter model in the same three formats: one closed surface in one part, normal view only. See The lighter model and patches. |
| `human-muscle-rig.lite.noclips.usdz` | The lighter model's USDZ without the examples' timeline: the same model and rest pose, no animation. For an app that plays its own motion. |
| `human-muscle-rig.face.glb`, `.face.meshopt.glb`, `.face.usdz` | What makes a face, to load beside the figure in the same three formats: the muscles of face and jaw, eyes, teeth. See Face. |
| `human-muscle-rig.cover.glb`, `.cover.meshopt.glb`, `.cover.usdz` | The skin, its hair and the fat beneath it, to lay over the figure, with its face or without. See Skin and fat. |
| `human-muscle-rig.complete.glb`, `.complete.usdz` | The figure with its face and all that covers it, in one file with all clips. |
| `human-muscle-rig.clip.<clip>.usdz` | One example clip each (skeleton, animation, one invisible triangle). Play it on the main figure, full or lighter. |
| `human-muscle-rig.clip.<clip>.json.deflate` | The same clip as data: every frame's joint rotations and the root translation, compact (about 5 kB per second of motion). See Compact clip files. |
| `human-muscle-rig.setup.<setup>.glb`, `.usdz` | The props of one setup (equipment) as static meshes in the figure's world. See Equipment. |
| `human-muscle-rig.json` | Structures, groups, joints, clips and poses (with the muscles the examples use), equipment, palette layout, the lighter model's variant, the patches and the key of the skeleton (`compatibility`, see Versions). One file for both models. |
| `human-muscle-rig.motion.json` | The example poses and clips as data: named angles, holds and keys, each a template for your own. See Motion files. |
| `human-muscle-rig.ports.json` | Reference data for a port of the pose rules to another language: poses and clips that use every rule, and the pipeline's result of each step. See Testing a port. |
| `human-muscle-rig.palette.png` | The default palette, for reference. Serves both models. |
| `human-muscle-rig.NOTICE.md` | Attribution you must show. |
| `human-muscle-rig.build.json` | The build record: the commit the files were built from, whether the tree had changes, when, the version and the hashes of the metadata and of the skeleton. See Versions. |
| `human-muscle-rig.SHA256SUMS` | The SHA-256 of every other file. |

A second folder, `dist-female/`, holds the same set of files for the female body, each name beginning with `human-muscle-rig.female.` (The female body).

The release is one flat folder, and every file in it is named after the model (`<clip>` and `<setup>` are the names in the metadata; `clip` and `setup` in a name keep a clip called `lite` from meeting the lighter model). So an app can add the files to its target as a group, which copies every file to the top of the app bundle, with no name meeting a name of the app's own and each file saying whose it is. Paths in the metadata are relative to it and are plain file names: take them from `files`, `clips[].usdFile`, `clips[].dataFile` and `setups.<setup>.files`, never build them.

Metres, +Y up, +Z is the figure's front, +X its left. The rest pose is the anatomical position (upright, palms forward); joint rest rotations are the identity, so joint axes are the model axes. For a natural stance show the pose `stand`: arms hanging, palms to the body.

## Layers and structures

The mesh has one part per layer, in the order of `layers[].index`: `muscles`, `bones`, `connective` (tendons, fasciae, cartilages, larynx) and `shell` (the smooth head; on the lighter model head, hands and feet as smooth forms). What makes a face lies in files of its own (Face), and so do skin and fat (Skin and fat). The complete files have the same four layers, there with the face in place of the smooth head, and then `fat`, `skin` and `hair` (`complete.layers`). Each layer has its own material; all materials sample the same palette texture.

This describes the full model; the lighter model has one part, `Body`, and shares everything else below (The lighter model and patches).

Every highlightable structure is listed in `structures[]` with a stable `id`, its `layer`, its palette `cell`, `side`, `group` and names in Latin, English and German. Paired structures exist as `<base>_r` and `<base>_l`; `mirror` names the twin. A structure of the layers `fat`, `skin` and `hair` lies in the cover's files, one with `part` in the face's, any other in the figure's.

`groups[]` collects structures under training terms (`abs`, `lats`, …) and maps terms of free-exercise-db and react-native-body-highlighter onto them. A structure has one `group` of its own, but a group's `structures` list can hold more: gluteus medius is a glute and also listed under `hip_abductors`. Highlight a group by painting every cell in its list. `region` (`upper_body`, `core`, `lower_body`, `whole_body`) is there for sorting a muscle list.

Some muscles lie directly under a fascia and would never show in the normal view: the lumbar erector spinae under the thoracolumbar fascia is the one that matters for training. Such a structure lists that fascia in `surface`. In the normal view, paint the `surface` cells together with the structure, so "lower back" lights up where people expect it. In x-ray and isolate, paint only the structure itself.

## Highlighting: rewrite the palette

Each vertex's texture coordinate points into the palette: `u` selects the structure's cell, `v` a baked shade (ambient occlusion plus a darker line where two muscles meet). You never touch the mesh. To recolour a structure, rewrite its cell in the texture.

Layout (`palette` in the metadata): `cells` (512) cells side by side, each `cellPixels` (4) wide, `rows` (8) rows high, so 2048×8 pixels. Row 0 is the top row of the image and the darkest:

```
factor(row) = shadeMin + (1 - shadeMin) * row / (rows - 1)
pixel(row, cell) = cellColor * factor(row)
```

A cell's default colour is the `defaultColor` of its structure where that has one (the parts of the eye, lips, brows, lashes, scalp and nails), else that of the layer whose `cells` range, or one of whose `moreCells` ranges, contains it. Sample the texture with **linear filtering and no mipmaps**; four-pixel cells make that exact along `u`, and `v` has to interpolate.

Skin, hair and eyes have shades of their own, which an app that shows no skin can pass over. A structure's `shadeMin` stands by channel in the place of the palette's, and with `fades` its colour is full at the share `from` of the rows and passes into that of the structure `into` at the last one, so that lips, brows and hair end softly in the skin. Highlighted, a structure goes by the formula above.

```
s = row / (rows - 1);  from = 1 without fades
pixel(row, cell) = cellColor * (shadeMin + (1 - shadeMin) * min(s / from, 1))
pixel(row, cell) += (intoColor - pixel(row, cell)) * max(s - from, 0) / (1 - from)
```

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
// paint every cell with its structure's defaultColor, else its layer's, once, assign `palette` as `map` of all layer materials,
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

## Camera

Where an app lets its user turn and zoom the figure, the release is reviewed over this range (`pipeline closeups`, [ADR 23](adr/23-app-views-closeups-and-outline-cuts.md)), and outside it nobody has looked:

| | Closest | Farthest |
|---|---|---|
| Height of the view at the point the camera orbits | 0.9 m, about half the figure | 2.4 m, the whole figure with its arms overhead |
| Distance at a vertical field of view of 35° (the web viewer) | 1.43 m | 3.81 m |
| Distance at 60° (RealityKit's default `PerspectiveCameraComponent`) | 0.78 m | 2.08 m |

Any azimuth; elevations from −15° (from below) to +60° (from above). The distance for another field of view is `height / (2 * tan(fov / 2))`. The review aims the closest view at the upper and at the lower half of the posed figure, so an app may let the point it orbits move over the figure.

- At 60° the closest distance lies within the figure's reach: an outstretched hand or a lying figure comes within a few millimetres of the camera, or passes behind it. Keep the camera outside the posed figure's bounds (its distance from the point it orbits at least the bounds' radius round that point and the near plane), or narrow the field of view (at 35° the same view keeps the camera 1.43 m away).
- With a floor, keep the camera above it: aimed low at a lying figure, −15° puts it under the floor.
- A view closer than 0.9 m shows the triangles: outlines between colours are smooth lines on both models, and the full model's hands and feet are bones and tendons.

## Display modes

| Mode | What it shows | three.js | RealityKit |
|---|---|---|---|
| normal | everything opaque | default materials | `blending = .opaque` |
| isolate | only the chosen soft-tissue structures, on the bones | palette alpha 0 for the other cells, `alphaTest: 0.5` | separate mask texture, see below |
| x-ray | the chosen structures solid, all other soft tissue as a translucent veil over the bones | isolate, plus the soft layers once more, translucent | isolate, plus a second instance of the figure, translucent |

Deep muscles are hidden under superficial ones in the normal view; x-ray and isolate show them, and in the normal view their patches show where they lie under the surface of others (The lighter model and patches). The lighter model has the normal mode only. With nothing chosen, x-ray shows the bones through the veil.

In isolate and x-ray, paint the chosen cells with `palette.isolateShadeMin` as the shade floor: their baked shading came from neighbours that are now hidden and would be too dark.

**three.js.** The viewer keeps two palette textures: the one above, whose alpha cuts out everything that is not chosen, and a copy with alpha 255 throughout for the veil. Each soft layer gets a second `SkinnedMesh` on the same geometry and skeleton, drawn after a depth-only pass of itself with `transparent: true, opacity: 0.22, depthWrite: false`, so the veil never blends with itself (see `viewer/src/engine/model.ts`).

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

## Skin and fat

The full model's skin and the subcutaneous fat beneath it come in files of their own, `cover.files`, on the same skeleton, with four parts in the order of `cover.layers[].index`: `fat`, `skin`, `hair`, and `head_skin` for the smooth head (Face). An app that shows neither needs neither file. To show them, load the file beside the full model and give it the same joint transforms every frame, the same palette texture and the same material settings, but drawn from both sides (`cover.doubleSided`): at the end of a deep fold, as under a raised arm, a strip of the skin a few millimetres wide shows its inside, and drawn from outside alone it is a hole. Light such a strip by its normals as the file has them. A renderer that turns the normal of a face it meets from behind shows a row of dots along every outline, where some faces are met so for a pixel each: `litAsItsFront` in `model.ts` takes that out of three.js' shader. Where yours cannot leave it, draw the front sides alone:

- **three.js:** bind its `SkinnedMesh`es to the full model's bones, `mesh.bind(new THREE.Skeleton(bonesOfTheFullModelByName, mesh.skeleton.boneInverses), mesh.bindMatrix)`: a compressed file keeps its scale in its own inverse bind matrices, so two files do not share a `Skeleton` (`addBeside` in [`viewer/src/engine/model.ts`](../viewer/src/engine/model.ts)). `visible` switches each, the hair with the skin (`with` of its layer).
- **RealityKit:** its `Rig` is a `ModelEntity` of its own with a material for each part; set `jointTransforms` on both entities. Hide a part by its material, as the x-ray recipe hides the veil's bones: `blending = .transparent(opacity: .init(scale: 0))`, `opacityThreshold = 0.5`. A material of your own needs `faceCulling = .none`. RealityKit works out the normals of a mesh on joints from its posed surface, not from the file's. The checks load the file and set its blend shapes; not run on a device.

**Morphs.** Joints alone leave the skin of a raised arm in creases, so skin and fat have morph targets as well (those of the hair move nothing): `cover.morphs`, nine for each shoulder, in the order of the glTF mesh's targets, in the USDZ blend shapes by `name`. The clips of the complete files carry their weights, no other clip does: set them in every frame from the pose you show. Each is one entry of the rotation of `joint` as `against` sees it, with both rotations in the figure's space: column `row` of the matrix of `against` times column `column` of that of `joint`, less 1 where `row` and `column` are the same. So all are 0 at rest, and some go below 0. In three.js `takeMorphs` in `model.ts` does it, in RealityKit:

```swift
struct Morph: Decodable { let name, joint, against: String; let row, column: Int }  // of `cover.morphs`

/// The rotation of a joint in the figure's space: those of the joints above it, then its own.
@MainActor func turn(of joint: String, in rig: ModelEntity) -> simd_float3x3 {
    let path = rig.jointNames.first { $0.hasSuffix("/" + joint) } ?? joint
    var rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    for (name, transform) in zip(rig.jointNames, rig.jointTransforms) where path == name || path.hasPrefix(name + "/") {
        rotation *= transform.rotation
    }
    return simd_float3x3(rotation)
}

/// Gives skin and fat the weights of their blend shapes; after every change of `jointTransforms`.
@MainActor func takeMorphs(_ cover: ModelEntity, _ morphs: [Cover.Morph]) {
    guard var shapes = cover.components[BlendShapeWeightsComponent.self] else { return }
    var weights: [String: Float] = [:]
    for morph in morphs {
        let a = turn(of: morph.against, in: cover), b = turn(of: morph.joint, in: cover)
        weights[morph.name] = dot(a[morph.row], b[morph.column]) - (morph.row == morph.column ? 1 : 0)
    }
    for i in shapes.weightSet.indices {
        shapes.weightSet[i].weights = BlendShapeWeights(shapes.weightSet[i].weightNames.map { weights[$0] ?? 0 })
    }
    cover.components.set(shapes)
}
```

The skin is one closed surface in nine structures, each with a cell of its own: `skin` (the body's), `skin_head` (from under the jaw up), `scalp`, `lips`, `eyebrows`, `nails`, and the front of the eyes, `eye_front`, `iris_front` and `pupil_front`, over which the skin runs on just in front of the eyeballs. Give `skin` and `skin_head` the same paint. The part `hair` holds `hair` and `eyelashes`, with the single hairs of the brows in the cell of `eyebrows`; without it the hair looks cropped.

**Another person** is a few cells: skin in `skin` and `skin_head`, with `lips` a little darker and redder; hair in `hair`, `scalp`, `eyebrows` and `eyelashes`; eyes in `iris_front`.
Keep each one's `shadeMin` and `fades` and repaint what fades into the skin with it, and no border shows (Highlighting: rewrite the palette). For a bald head leave the part `hair` out and fill every row of `scalp` with the skin's colour.

The fat beneath the skin has eleven structures: `subcutaneous_fat_chest`, `_abdomen` (with the flanks), `_back`, `_buttocks` (with the hips), `_upper_arm`, `_thigh`, `_thin` (forearms and lower legs), `_neck`, `_head`, `_hand` and `_foot`. Lids, lips, ears, nose and nails have none beneath them. Hide `_thin`, `_neck`, `_head`, `_hand` and `_foot` to show the main depots over the muscles. All take paint like any other structure and belong to the soft layers' veil in x-ray. The lighter model has neither layer.

Thickness varies within the depots. Each body has [regional targets and a local distribution](adr/44-skin-and-fat.md) based on measurements. The outline rounds out over prominent muscles and the fat thins in tight folds. A depot boundary is a cut for display. Adjacent depots share the same positions and joint weights along it.

On the female body the skin rises into breasts. Their fat belongs to `subcutaneous_fat_chest`, and the mammary gland inside is a structure of the fat layer of its own, `mammary_gland` (cell 503), which the male body does not have. The gland has `coveredBy: ["subcutaneous_fat_chest"]`: hide that depot, or highlight the gland in x-ray, to show it. The breasts have no nipple or areola. They move with the rib cage, and with a raised arm inwards and up.

**What a shown cover hides, leave out.** Both layers fit over the underlying meshes at rest. In motion, skinning alone can still let surfaces cross, especially under a raised arm. Follow these rules in the solid view.

- **With the skin shown,** draw no other layer: at rest it hides all of them.
- **With fat shown,** leave out every structure with `coveredBy` whose listed fat structures are all shown (the patch cells on it as well, `patches[].covering`): at rest the fat hides it. Structures without `coveredBy` stay drawn: the fat leaves some of each bare (nose, ears, eyes, fingers and toes).

The viewer does both; in x-ray nothing is left out, as the cover is veiled. The check "skin and fat cover" measures what still shows, drawn so, in every example: the skin or fat seen from inside where it folds through itself, and structures the fat does not hide ([ADR 44](adr/44-skin-and-fat.md)).

The figure is placed by the full model's own layers: leave the cover out wherever you look for its lowest point or what touches the floor or a prop. Where it rests on fat (lying on the back, sitting) the skin can lie a few millimetres in the floor.

## Face

The figure has a smooth head, the structure `head`. What makes a face lies in files of its own, `face.files`: the muscles of face and jaw, eyes, teeth, tongue, ears and the cartilages of the nose. An app that shows none needs neither the file nor this section. Its four parts, in the order of `face.layers[].index`, each go `with` a layer of the figure and share its colour, cells and view modes. To show the face, load the file beside the figure as you load the skin's (Skin and fat), show each part with its layer, and leave out the structures that `face.replaces` names, which is the smooth head.

The skin has a shape for either head. The face's is in the parts `skin` and `hair`. With the smooth head show the part `head_skin` along with the skin, and leave out the structures it `replaces`: the skin, the hair and the fat of the head. It runs on into the skin of the neck, and its cell is that of `skin`, so it takes the skin's paint by itself. Leave it out with the face.

- **three.js:** leave structures out by dropping their triangles from the index (`leaveOut` in [`viewer/src/engine/model.ts`](../viewer/src/engine/model.ts)); then no view mode has to know of it.
- **RealityKit:** leave structures out with an opacity mask that is black in their cells and an `opacityThreshold` of 0.5, as isolate does (Display modes). The smooth head is all of the figure's part `shell`: hiding that by its material does as well. Not run on a device or by the checks.

## Animation

The example clips are listed in `clips[]`. Every clip keys every joint, so playing one never depends on what ran before. Clips of your own: see Your own poses and clips.

**glTF runtimes:** one animation per clip, named like the clip, 30 fps, linear. A channel has keys only at the frames its values need: the interpolation (slerp for rotations, linear for the root's translation) gives every baked frame back within 0.002° and 0.01 mm, and a joint that stays where it is has one key at time 0. Channels may share samplers and arrays, and keys need not fall on every frame, so read a channel by interpolating, not by taking the n-th key as frame n.

**RealityKit, per-clip files (verified):**

```swift
let carrier = try await Entity(contentsOf: clipURL)            // human-muscle-rig.clip.crunch.usdz
let source = carrier.findEntity(named: "Rig")!
let clip = source.availableAnimations.first { $0.definition is SampledAnimation<JointTransforms> }!
rig.playAnimation(clip.repeat(), transitionDuration: 0.3)
```

**RealityKit, single file (verified):** the main USDZ holds all clips on one timeline; frame 0 is the rest pose. Slice with the clip's `usdStart` and `usdEnd`. The animation has samples only at the frames where some joint or the root needs one (frames between two samples are interpolated; every frame of a clip is within 0.002° and 0.01 mm of the baked one):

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

### Compact clip files

A clip as USDZ plays by itself, but an app that stops it, scrubs it or runs it at another speed sets the time itself, and a clip as data does that without RealityKit's clock. Each example clip ships as `dataFile` (`human-muscle-rig.clip.<clip>.json.deflate`): JSON in the form of `BakedClip` (Motion files; the same fields as the clip in `clips` of the metadata, with `rotations` per joint that leaves the rest pose, a quaternion for each frame, and `rootTranslation` for each frame), quaternions to 5 decimals and translations to 0.1 mm, compressed with raw DEFLATE (RFC 1951, no header, no checksum). That is what `NSData.decompressed(using: .zlib)` and `COMPRESSION_ZLIB` read; in Python `zlib.decompress(data, -15)`. It holds the baked frames within 0.01° and 0.1 mm (a test), and is about 1/11 of the USDZ and of `baked.json` (the examples: 25.6 s of eight clips, 129 kB; as USDZ 1.42 MB, as `baked.json` 1.42 MB). `pipeline motion` writes the same file beside the USDZ of each clip of your own.

```swift
/// A compact clip file (`dataFile` of a clip): raw DEFLATE (RFC 1951) of JSON in the form of `BakedClip`.
func loadClip(at url: URL) throws -> BakedClip {
    let json = try (Data(contentsOf: url) as NSData).decompressed(using: .zlib) as Data
    return try JSONDecoder().decode(BakedClip.self, from: json)
}

/// The joint transforms of a baked clip at `time` seconds, between two frames by slerp.
func jointTransforms(of clip: BakedClip, at time: Double, joints: [String], rest: [Transform]) -> [Transform] {
    let position = min(max(time, 0), clip.duration) * Double(clip.fps)
    let frame = min(Int(position), clip.frames - 1), next = min(frame + 1, clip.frames - 1)
    let t = Float(position - Double(frame))
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        guard let q = clip.rotations[joint] else { continue }
        let a = simd_quatf(ix: q[frame][0], iy: q[frame][1], iz: q[frame][2], r: q[frame][3])
        let b = simd_quatf(ix: q[next][0], iy: q[next][1], iz: q[next][2], r: q[next][3])
        transforms[i].rotation = simd_slerp(a, b, t)
    }
    let from = SIMD3<Float>(clip.rootTranslation[frame]), to = SIMD3<Float>(clip.rootTranslation[next])
    transforms[0].translation += from + (to - from) * t
    return transforms
}
```

Playing it, with `meta` the metadata decoded by your own types, `info` the clip's entry in its `clips`, `folder` the folder that holds the release, `rig` the figure's `ModelEntity` and `clock` the time the app has reached in seconds (it sets the clock to play, to stop or to scrub, and wraps it by `clip.duration` for a loop):

```swift
let restTransforms = rig.jointTransforms                          // before anything played
let joints = meta.joints.map(\.name)                              // in the order of rig.jointNames
let clip = try loadClip(at: folder.appending(path: info.dataFile))

// on every update, with the clock the app keeps: it sets it to play, pause or scrub (wrap it by clip.duration for a loop)
rig.jointTransforms = jointTransforms(of: clip, at: clock, joints: joints, rest: restTransforms)
```

The RealityKit check compiles this code and runs it on every build: each compact file decodes, and set on the figure at every frame of its clip and half way between two it gives what the clip's USDZ animation shows there, and the pipeline's reference samples.

## Your own poses and clips

The pipeline bakes the example poses and clips with the rules below. `viewer/src/engine/rig.ts` is the reference implementation for posing at runtime (checked against the pipeline): `Rig.solve` takes named angles and returns the local rotation of every joint with these rules applied, and `Rig.compose`, `limit` and `easy` give one joint's rotation and its range.

**Example poses (verified):** `poses` in the metadata holds static poses (`handstand`, `deep_lunge`, `side_split`, …). Each lists the rotation of every joint that leaves the rest pose as a quaternion `[x, y, z, w]`, and a `rootTranslation` that puts the lowest point of the posed figure on the floor, or the figure onto its equipment (see below).

```js
for (const [name, q] of Object.entries(pose.rotations)) bones.get(name).quaternion.fromArray(q);
root.position.fromArray(rest.root).add(new THREE.Vector3(...pose.rootTranslation));
```

```swift
var transforms = restTransforms                                 // rig.jointTransforms before anything played
for (i, joint) in meta.joints.enumerated() {
    if let q = pose.rotations[joint.name] { transforms[i].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
}
transforms[0].translation += SIMD3<Float>(pose.rootTranslation)
rig.jointTransforms = transforms
```

**Your own poses:** every joint in `joints[]` lists its named rotations in `dof`, each with a unit axis; the rest rotation of every joint is the identity. A positive angle does what the name says on either body side (`flexion` bends forward, `abduction` lifts away from the body). Build the joint's rotation by multiplying the axis rotations in the order `dof` lists them, the first being the outermost:

```
q(joint) = rot(dof[0].axis, angle0) * rot(dof[1].axis, angle1) * ...
```

The upper arm has four rotations for its three degrees of freedom. `horizontal` comes first: it turns the arm about the trunk's vertical after `flexion`, `abduction` and `rotation` have placed it, so an arm held out to the side swings back behind the body (`abduction: 80, horizontal: -40`, as in the pose `doorway_stretch`) or round to the front. At 0 the other three mean what they meant without it. Several angle sets then give the same arm; `Rig.decompose` reads one back with `horizontal` at 0 wherever the other three reach it exactly within their limits. `flexion` reaches -130 behind the body, past the arms square to the trunk of a back lever (-90) to a German hang; the shoulder rhythm turns the blade down as the arm goes back, and up again as it rises behind past about -107. An arm raised to the side turns outward with it (`arm_turn`): beyond about 134 of `abduction` it needs `rotation`. `abduction` ends at 170: the rest pose holds the arm 10.7° out, so 170 stands it upright beside the head, and 180 put the upper arm into the head.

The shin has a second rotation, `rotation`, about its own length as `flexion` has placed it: positive turns the foot outward under the knee, on either side, as the thigh's `rotation` does at the hip. It leaves the ankle where it is. A bent knee turns this way, and a squat on feet planted turned out needs it: with the shin turned about 20° inward the knees bend over the feet instead of falling inside them. A straight knee is locked: the limits (-30 to 40, `easy` -25 to 30) are those of a bent knee, and the rule `knee_rotation` (Limits of a pose) leaves a straight one -5 to 10. The surface holds at the ends of the range with the knee bent 90° and fully bent.

The hand's `flexion` turns about a line square to the forearm and parallel to the palm: at `flexion` -94 the palm lies square to the forearm, flat on the floor under an upright one (the limit is -115, past `easy` -60: a handstand's wrists lean a little past -94, and a lean on flat palms with the shoulders 20 cm ahead of the wrists takes about -110; the surface holds there). Until 2026-11-18 the line lay 20° off square, so a hand angle with `flexion` written before then gives another hand now; `deviation` is unchanged.

Each joint also carries `limits`, the range of motion per rotation in degrees: `limit` is how far a rotation may go (the range of a very flexible person; the build checks that the surface still holds there, and that a limb's own rotations keep its upper arm or thigh out of the trunk), `easy` how far the joint goes by itself before its neighbours should start to help. Clamp to `limit`; use `easy` to decide when a reaching hand brings the shoulder blade and the spine along. The joints of the spine and of the neck have ranges of their own, as a body bends and turns there. `root` has no limits: it turns the whole figure. A rotation at the end of its range asks something of the others: `jointRules` and `contact` (Limits of a pose).

Six things the pipeline does for its own poses and clips, which you have to do as well when you pose by hand:

- **In-between joints.** `upper_arm`, `thigh` and `radius` come with joints named `<joint>_ease1` and `_ease2`, `forearm` and `shin` with `_ease1` alone (the side comes last: `thigh_ease1_r`). They carry the soft tissue around the joint so that a large rotation bends it in stages. Each has an `ease` entry: `{"of": "thigh_r", "share": 0.333333}` (a third and two thirds, a half where there is one). Set its rotation to that share of the rotation of the joint it belongs to: `slerp(identity, q(of), share)`. Bones do not follow them, so forgetting this only costs deformation quality.
- **Shoulders drawn up.** `shoulder.elevation` lifts the whole shoulder, as in a shrug or in a hang, where the weight draws it up beside the head. It turns the collarbone up at the breastbone, and the blade turns back on it by most of that, or it would tip off the ribs. `drivers.with` lists what a rotation so brings with it on its own side, by joint and rotation: `{"acromion.level": {"shoulder.elevation": -0.85}}` adds -0.85 times the pose's `shoulder.elevation` to `acromion.level`. Do this first, on the angles. The arm keeps its direction. How much a pose needs goes by what loads the arms: 21 hanging by the hands, where the body's weight pulls the shoulders up beside the head; 7 to 8 pushing up overhead, as in a handstand; 0 with the arms held up freely, which the rhythm below raises enough. An arm goes no further up on the chest than some 156 in most people, so arms straight overhead take a bent-back upper spine as well (`arms_overhead`).
- **Shoulder rhythm.** A raised arm takes the shoulder girdle with it. Collarbone and blade turn as a chain: `girdle` at the breastbone carries both, `shoulder` in the same place is the pose's own, `acromion`, where collarbone and blade meet, turns the blade on the collarbone. No pose sets `girdle` and `acromion` (`driven` in `joints[]`). `drivers.shoulder_rhythm` holds the rule: for an arm lifted `a` degrees from its hanging direction and pointing `b` degrees behind the plane of the shoulders (`asin` of minus its z in the trunk's axes, 0 in front), take `t = r(a) - 2 * r(b)` with `r(x) = clamp((x - from) * share, 0, limit)` (an arm hanging back behind the trunk turns the blade down; one at shoulder height swung back within the limit of `horizontal` still turns it up, by less) and add `t` times its number to each rotation `split` names, on the arm's side. Then pre-multiply the arm's rotation by the inverse of what the joints between the trunk and the arm turn together (`girdle`, `shoulder`, `acromion`, `scapula`, in this order), so that the arm keeps the direction you gave it. It applies to every pose, arms that carry weight included: a body turns the blade up with a raised arm whether or not the hand bears weight. Weight on the hands changes how high the blade sits and how far round the chest it slides, which a pose sets with `scapula.elevation` and `protraction`.
- **Collarbone.** The shoulder blade's own joint lies inside the chest, so that the blade glides over the ribs when a pose turns it. The collarbone has no rotations of its own. Each entry of `drivers.follow` names a `joint` that follows another (`of`): `point` is where the two meet in the rest pose (right side; mirror x for the left). Rotate `point` with `of` about its place, then with each joint above it up to, not with, the parent of `joint`, and turn the collarbone by the shortest arc from its rest direction to that point.
- **Riders.** Joints with a `keeps` entry ride on their parent's bone and keep the orientation of the joint `keeps` names. Muscles that cross the shoulder hang between two of them and so run straight. When all other rotations are set, give each `q = inverse(world rotation of its parent) * (world rotation of keeps)`. No bone follows them, but without them these muscles twist with the arm. Between the frames of a clip they interpolate as every joint.
- **Floor contact.** Rotating `root` turns the whole figure; nothing moves it back onto the floor. Either take `rootTranslation` from a pose, or lower the figure by the smallest y of your posed vertices.

`pipeline/pose.py` is the reference for all of these (about 100 lines). The poses in the metadata already contain their results, including arms that hang by gravity and rest against the body (`hang`, see Motion files), which only the pipeline computes. A port of these rules tests itself against `human-muscle-rig.ports.json` (Testing a port), as `viewer/src/engine/port.test.ts` tests the reference runtime.

**Fingers.** The figure has 128 joints, of which 46 ride on a bone (above) and 16 lie in between. Each finger bends at three joints of its own, square to its bones: `index_01`, `index_02`, `index_03`, and likewise `middle_`, `ring_` and `little_`, each with `_r` or `_l`; the thumb has `thumb_01` to `thumb_03`. They replace the earlier row joints `fingers_01_r` and the rest, which are gone: a pose or clip that set them sets the chains below instead.

`chains` names runs of joints that one entry of a pose sets: `spine`, `neck`, and the finger rows `fingers_01` to `fingers_03` (that row of all four fingers, on both hands: `index_01` to `little_01`, and so on). A single angle applies to each joint of the chain, a list gives one per joint. To close one finger round a bar, set its own joints.

**Your own clips:** a clip is a list of keyed poses. Pose the keys with the rules above, interpolate each joint's rotation between them (the pipeline uses slerp with a smooth ease in and out, `u = s²(3 − 2s)`), and set the result every frame (`quaternion` of the bones in three.js, `jointTransforms` in RealityKit), with that frame's root translation. On equipment and on hands and feet, the holds of the next section give that translation, and the root's rotation where the figure has to turn.

A key that the motion should go through without stopping (the hands keep their place on a bar through a chin-up, where a key halfway must not make them slide) is an option of motion files that the pipeline bakes: a key written with `"pass": true` joins the keys before and after it under one ease, and the joints follow a smooth curve through them. The baked clip in the files has no such key; an app interpolating its own keys does the same by easing over the run of keys instead of at each (`Motion.sample` in `pipeline/pose.py`: Catmull-Rom built from slerps; `sample` in `viewer/src/engine/keys.ts` is the same in the reference runtime and agrees with it to 0.001°, measured at 0.0002°).

### The other side

A pose or clip of a one-sided movement is written for one side. The other is its mirror image in the plane x = 0, which the app makes as it shows it. The skeleton at rest, the muscles, the anchors and the lighter model are alike on both sides (only skull and spine are not quite), so nothing has to be placed or solved anew:

| | On the other side |
|---|---|
| `rotations`, of a pose or each frame | a joint has its twin's (`joints[].mirror`, itself on the midline) as `[x, -y, -z, w]` |
| `rootTranslation` | `[-x, y, z]` |
| `use`, and roles of your own | the twins of the structures (`structures[].mirror`; one without it stays) |
| `hold`, `holds` | the twins of the anchors (`_r` and `_l` change places; one without a side stays), each target's `point`, `axis` and `normal` with x negated, a `body` target's `anchor` its twin; `prop`, `tilt` and `from` stay |
| `props` of a setup | `at` with x negated, a band's `anchor` its twin; no shape has a right and a left |

```js
const twin = new Map(meta.joints.map((joint) => [joint.name, joint.mirror]));
const otherSide = ({ rotations, rootTranslation: [x, y, z] }) => ({
  rotations: Object.fromEntries(Object.entries(rotations).map(([joint, [x, y, z, w]]) => [twin.get(joint), [x, -y, -z, w]])),
  rootTranslation: [-x, y, z],
});
```

Do it once, to the pose or the interpolated frame before it goes onto the figure; the stretch, the centre of mass and the angles read off what is shown are then those of the side shown. An animation the engine plays by itself shows the side written: set the frames yourself (Compact clip files). Put each prop's node of the setup's file at its mirrored `at`; rings and a band come out of their rules unchanged (Rings, A band), from the mirrored `hold` and `props` and the figure as shown, so that a ring stays in the hand that holds it. In three.js, which turns the faces of a node scaled by a negative number the right way out, it is simpler to place rings and band for the side written, by the joints as that side has them, and to scale the setup's node by −1 along x.

`viewer/src/engine/mirror.ts` does this for the viewer's switch "Other side"; its tests hold the examples to the table.

### Motion files

Poses and clips can be kept as data: a motion file, in JSON, checked by [`schema/motion.schema.json`](../schema/motion.schema.json). Each of its objects has fixed keys and each value one type, so that plain `Codable` types read it in Swift (below); a reader ignores keys it does not know. It has up to four sections, `poses`, `clips`, `setups` and `anchors`, each by name (lowercase letters, digits and `_`), and says with `"body": "female"` that it is written on the female body (The female body); without, on the male one:

```json
{
  "poses": {
    "reach": {"angles": {"upper_arm_r": {"flexion": 120}, "forearm_r": {"flexion": 20}, "spine": {"rotation": 3}}},
    "low_hang": {"base": "chin_up_hang", "angles": {"forearm": {"flexion": 30}}}
  },
  "clips": {
    "slow_push_up": {"loop": true, "keys": [
      {"time": 0.0, "pose": "plank"},
      {"time": 0.3, "pose": "push_up_top", "hold": {"flat_palm": {"pin": true}, "ball": {"pin": true}}},
      {"time": 2.5, "pose": "push_up_bottom"},
      {"time": 4.0, "pose": "push_up_top"}
    ]}
  }
}
```

**A pose** gives `angles`: degrees by rotation name (`dof` of `joints[]`) for a joint (`upper_arm_r`), for both twins of a paired joint at once (`upper_arm`), or for each joint of a chain of `chains` (`spine`). `chains` gives a chain one angle per joint instead, bottom to top: `{"spine": {"flexion": [3, 7, 11, 10, 8]}}` (not for a rotation that `angles` gives the same chain). A joint given twice, by its own name and as a twin or in a chain, adds the angles. `root` turns the whole figure. A pose may also have:

| Entry | Meaning |
|---|---|
| `base` | another pose to start from: each of its entries applies unless this pose has one of the same name; a joint, twins or chain in `angles` or `chains` replaces every rotation the base gives that name. The examples count as written in `rig/motion/`, not as shipped (which spell every joint out): over a twin the base writes, write the same twin (`forearm` over `forearm`) to replace it; a joint written by its own name (`forearm_r`) adds to the twin. `pipeline motion` and the viewer agree on it; a port of the rules reads the names of the file it is given. |
| `setup` | the equipment it is shown on (Equipment) |
| `hold` | what keeps it in place instead of the floor under its lowest point, by anchor (below) |
| `lift` | metres above the floor at which the lowest point rests; not with `hold` |
| `hang` | joints whose limb hangs by gravity: straight down from the joint, swung out until it rests against the body; angles given for such a joint apply on top. Computed by the pipeline only. `[]` lets none hang where the `base` does. |
| `reach` | legs, by their thigh, and arms, by their upper arm (`thigh`, `upper_arm` for both), that bend to their held feet and hands: thigh, shin and foot turn as little as they must for that leg's `heel` and `ball` to be on their targets with the sole flat; upper arm, forearm, its twist and hand for the anchor of that hand to be on its target, the hand keeping its turn as the hold asks (Equipment, Limbs that reach). Shown by itself, a pose bends a limb only where its places are held. |
| `step` | `true`: a step of the file's clips, nothing to show by itself; the viewer leaves it out of its list of poses. The examples' file marks its own |
| `use` | the muscles the pose uses, by role, each with its intensity, as in the metadata (Roles); an id without `_r` or `_l` stands for both sides. `{}` says that no muscle has to work, as in a stretch one lets go into. A `base` does not hand its own on. |
| `plumb` | `true`: placed by gravity. Placed by its `hold` and its limbs bent, the figure turns as a whole about the one axis the hold leaves it free to turn about (two hands on a bar, or on two rings) until its centre of mass lies in the upright plane through that axis: under it where it lies below as placed, over it where above (Equipment, Placed by gravity), so that the root's own turn need not be found by hand. Refused where the hold leaves no turn free (hands and feet), more than one (one hand) or one about an upright axis (the floor). |

**A hold** names anchors of `anchors` (without `_r` or `_l`: both twins) and where each is held. In the form of the metadata (Equipment) the targets are:

| Written | In the metadata |
|---|---|
| `{"prop": "floor"}` | `{"kind": "plane", "prop": "floor", "point": [0, 0, 0], "normal": [0, 1, 0]}` |
| `{"pin": true}` | `{"kind": "pin"}`: where the anchor was when the hold began; a pose shown by itself ignores it |
| `{"prop": id}` of a cylinder | `line` through its `at` along its `axis` |
| `{"prop": id, "at": d}` of a cylinder | `point` at `at + d · axis` |
| `{"prop": id}` or `{"prop": id, "face": f}` of a box | `plane` of its top, or of the face `f` (`top`, `bottom`, `left`, `right`, `front`, `back`, as the figure sees them): `normal` out of the box, `point` the middle of the face |
| `{"anchor": name}` | `{"kind": "body", "anchor": name}`: on another place of the same body; without `_r` or `_l`, the twin on the held anchor's side (`{"flat_palm": {"anchor": "instep"}}` holds each hand on the foot of its side). It moves nothing (Equipment). |
| `{"prop": id}` or `{"prop": id, "swing": [x, z], "tilt": t}` of a ring | `point` where the ring's tube lies when its strap is taut, with `"tilt": t` (0 without): `x` and `z` metres from straight below its `at`, as far from `at` as `2 r cos t + √(L² − 4 r² sin² t)` (`L` its `strap`, `r` its `radius`): `at + (x, −√(reach² − x² − z²), z)`. Held by `palm`, `false_grip` or `palm_heel` of one hand, one hand per ring, `|t| < 90`, and below `at` (Equipment, Rings). |
| `{"prop": id}` of a band | refused: a band holds nothing; its end is its own `anchor` (Equipment, A band) |

**A clip** has `keys`, each `{"time": seconds, "pose": name}` with options, from 0 s on in order of time; `loop` if it ends in the pose it begins in; `setup` for its equipment. Options of a key: `hold`, which applies from this key on (without it the key takes its pose's hold, else the one before, and an anchor the hold before pins stays pinned; a clip has holds from its first key on or none; one that pins where the clip begins holding, at its first key or the first after a flight, comes after its pose's own hold, which places that frame, so a clip pinned from its first key starts where its pose's hold puts it; coming down after a flight on pins alone is refused); `letGo`, anchors held at this key (named as in `hold`) that are let go from this key on while the rest stays held, so that a hand or foot leaves its place and a later key's hold takes it again where it comes down, a limb that reaches bending it onto that hold's target (not at the last key; in the clip's `holds` the rest begins at the key's time, after the key's own hold where it begins one, so two entries can share a time); a limb that reaches to one still reaches to it in the key's frame and lets its bend go by the next key, and the root likewise the shift the anchor gave it; letting go of all a key holds makes the figure fly (an entry `{}` in `holds`) until a later key takes a hold, which one has to: in the air its centre of mass follows the throw under gravity from where it took off to where it lands, in the time the keys give (Equipment, "Letting go and flying"; a long flight throws high, `g T²/8` above the line between, and a jump onto a bar needs the time short enough that the body still rises at the catch); `reach`, by the same rule (`[]` ends it, and a limb it leaves out lets its bend go by the next key as one let go does; the heel and ball of each leg it names need a hold, and each arm one anchor of its hand); `plumb`, the key's frame placed by gravity as a pose's `plumb` places it (without it the key takes its pose's; a key passed is not at rest and takes none, and `plumb` written with `pass` is refused): from key to key the turn it gives eases as the joints do, and a key that stops without it keeps its own turn; `pass` (above); `hop`, the height in metres of a jump on the way to this key (not with holds). `checkAt` lists times worth a close look. A clip may have `use` as a pose does, and beside it `effort`, how hard each of these muscles works as the clip goes on (Roles, Over a clip).

**A setup** lists its props as `setups` in the metadata does: `{"props": [{"id": "bar", "kind": "cylinder", "at": [0, 2.3, 0], "axis": "x", "radius": 0.014, "length": 1.2, "finish": "steel"}]}`, with the words that say how each looks (Equipment, How a prop looks).

**Places of your own** (`anchors`) add to the metadata's anchors, in the form `rig/anchors.yaml` writes them, in the rest pose's model axes (+X the body's left, +Y up, +Z front, metres): `joint` and `at`, a point on the skin that moves with the joint; `facing`, the direction the skin faces out of the body there; `region`, joints (by name, twins or chain) whose surface lies against what holds the place; `within`, the part of the region that close to the point that rests on a plane. On a paired joint (`"joint": "hand"`), or with a point off the body's middle on another joint, the place exists for both sides, `<name>_r` as written and `<name>_l` mirrored. A name may not be one of the metadata's. `{"anchors": {"hip_point": {"joint": "pelvis", "at": [-0.09, 0.05, 0.12], "facing": [0, 0, 1], "region": ["pelvis"], "within": 0.03}}}` with `{"hold": {"flat_palm": {"anchor": "hip_point"}}}` puts each hand on its hip. `placesOf` in `viewer/src/engine/holds.ts` turns them into the metadata's form for the runtime (`Holds.define` adds them; `open` and `playClip` do both), as `anchors.parse` does in the pipeline.

**The repo's short form.** `rig/motion/` writes its files in YAML and shorter: a pose's angles beside its other entries (`upper_arm: {flexion: 168.4}`, a list on a chain), a key as `[time, pose]` or `[time, pose, options]`, a target as a string (`floor`, `pin` or a prop's id), `check_at`, and `public`, the repo's mark for a pose that ships in the metadata. The pipeline reads YAML in either form and JSON in the public form only, so that every JSON file it takes is one that Swift reads; what it writes is in the public form.

**The examples (verified)** ship as `human-muscle-rig.motion.json`, named in `files.motion` of the metadata: every pose of `poses`, every clip with the poses its keys name, and the setups they use. Each pose there needs nothing else: no `base`, `chains` or `hang`, and every joint by its own name, so `Rig.solve` takes its `angles` as they are, and with `Holds.pose` for its `hold` (converted as above), its `reach` and its `lift` gives the pose's `rotations` and `rootTranslation`, within 0.01° and 0.1 mm (`viewer/src/engine/motionfile.test.ts`). A key of a clip that stops on a frame gives that baked frame the same way; where the clip has holds, `clipFrames` (`viewer/src/engine/clipframes.ts`) places its frames one after the other and bends the limbs that reach. `playClip` in `viewer/src/engine/keys.ts` does the whole of it for a clip of a motion file: each key's pose by `Rig.solve`, the frames by `sample`, the holds and `reach` of the keys (a key's own, else its pose's, else the one before) and `clipFrames`, or the floor with each frame's `lift`; it gives the local rotations and the root translation of every frame, which agree with the baked frames of every example clip to 0.01° and 0.1 mm (measured: 0.0003° and 3 µm; `keys.test.ts`). Copy one and change it.

- `hang`: in the examples the angles of an arm that hangs (in `stand`, the poses built on it, `doorway_stretch` and `overhead_triceps_stretch`) are those the pipeline found, so any runtime reproduces the pose. Bend the trunk and such an arm keeps its angles instead of hanging anew; write `hang` and bake the file (below) to let it hang again.
- `pass` stays on the keys as written; the baked clip holds its result, and `sample` in `viewer/src/engine/keys.ts` plays the keys, `pass` included.

**In Swift (verified on macOS 27).** These types read any motion file, the examples among them, and the `baked.json` that `pipeline motion` writes (below), with a plain `JSONDecoder`: their decoding is the one Swift synthesizes, without a key strategy. Angles and times are `Double`; rotations and translations are `Float`, as `simd_quatf` and `Transform` take them; `fps` and `frames` are integers. The RealityKit check compiles this code and runs it on every build: it reads the examples and the baked file of them, holds what they say to the metadata (every pose and clip it names, their joints, rotations, setups and holds, keys that name poses in order of time, a rotation for each frame), and sets each baked pose and the frame of each key of a baked clip that falls on a frame on the figure, which then stands as the metadata's pose and the file's own animation at that time show it.

```swift
/// A motion file: the examples (`files.motion` of the metadata) or a file of your own.
struct MotionFile: Codable {
    var poses: [String: PoseSpec]?
    var clips: [String: ClipSpec]?
    var setups: [String: SetupSpec]?
    var anchors: [String: AnchorSpec]?         // places of the file's own, beside the metadata's
}

struct PoseSpec: Codable {
    var angles: [String: [String: Double]]?    // degrees by rotation name, by joint, twins or chain
    var chains: [String: [String: [Double]]]?  // degrees for each joint of a chain, bottom to top
    var base: String?
    var setup: String?
    var hold: [String: TargetSpec]?            // by anchor
    var reach: [String]?                       // legs and arms, by thigh and upper arm, that bend to their holds
    var lift: Double?
    var hang: [String]?
    var plumb: Bool?                           // placed by gravity: turned about the axis its hold leaves free
    var use: [String: [String: Double]]?       // the muscles it uses: intensity by structure id, by role
}

struct TargetSpec: Codable {
    var prop: String?    // a prop of the setup, or "floor"
    var at: Double?      // on a cylinder: metres from its middle along its axis
    var face: String?    // of a box: top, bottom, left, right, front or back
    var pin: Bool?       // true: where the anchor was when the hold began
    var anchor: String?  // another place of the same body
}

struct AnchorSpec: Codable {  // as rig/anchors.yaml writes a place: right side for twins, model axes at rest
    var joint: String?
    var at: [Double]?
    var facing: [Double]?
    var region: [String]?
    var within: Double?
}

struct ClipSpec: Codable {
    var keys: [KeySpec]
    var setup: String?
    var loop: Bool?
    var checkAt: [Double]?
    var use: [String: [String: Double]]?  // as a pose's
    var effort: [String: [Double]]?       // how hard each works as the clip goes on: percent at even steps
}

struct KeySpec: Codable {
    var time: Double
    var pose: String
    var hold: [String: TargetSpec]?
    var reach: [String]?
    var pass: Bool?
    var hop: Double?
    var letGo: [String]?  // let go from this key on; all it holds: the figure flies until a later key holds
    var plumb: Bool?      // placed by gravity; without it, as its pose is
}

struct SetupSpec: Codable {
    var props: [PropSpec]
}

struct PropSpec: Codable {
    var id: String
    var kind: String     // box or cylinder
    var at: [Double]
    var size: [Double]?  // a box: along x, y and z
    var axis: String?    // a cylinder: x, y or z
    var radius: Double?
    var length: Double?
    var finish: String?  // how it looks (Equipment): what it is made of,
    var edge: Double?    // how far its edges are rounded,
    var bend: Double?    // and a bar that turns down into its legs
}

/// What `pipeline motion` bakes (baked.json): joint rotations, for an app without a solver.
struct BakedFile: Codable {
    var poses: [String: BakedPose]
    var clips: [BakedClip]
    var setups: [String: SetupSpec]
    var anchors: [String: Place]?     // the file's own places, as the metadata lists anchors
}

struct Place: Codable {               // as `anchors` of the metadata
    var joint: String?
    var offset: [Float]?
    var region: [String]
    var within: Float?
    var facing: [Float]?
}

struct BakedPose: Codable {           // as `poses` of the metadata
    var rotations: [String: [Float]]  // x, y, z, w by joint; a joint not listed stays at rest
    var rootTranslation: [Float]
    var setup: String?
    var hold: [String: HoldTarget]?
}

struct HoldTarget: Codable {          // as in the metadata
    var kind: String                  // plane, line, point, pin or body
    var anchor: String?               // body: the place of the same body it is held on
    var prop: String?
    var point: [Float]?
    var axis: [Float]?                // a line
    var normal: [Float]?              // a plane
    var tilt: Float?                  // on a ring: degrees it leans off its strap (docs/INTEGRATION.md, "Equipment")
    var from: Double?                 // on a ring in a clip: the time from which it moves here (Rings)
}

struct BakedClip: Codable {           // as `clips` of the metadata, with its frames
    var name: String
    var duration: Double
    var fps: Int
    var frames: Int
    var loop: Bool
    var usdFile: String
    var dataFile: String
    var setup: String?
    var holds: [TimedHold]?
    var rotations: [String: [[Float]]]  // by joint, x, y, z, w of each frame; a joint not listed stays at rest
    var rootTranslation: [[Float]]      // of each frame
}

struct TimedHold: Codable {
    var time: Double
    var hold: [String: HoldTarget]
}

/// The joint transforms of a baked pose. `joints`: the names of `joints[]` in the metadata, in their order;
/// `rest`: `rig.jointTransforms` before anything played.
func jointTransforms(of pose: BakedPose, joints: [String], rest: [Transform]) -> [Transform] {
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        if let q = pose.rotations[joint] { transforms[i].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
    }
    transforms[0].translation += SIMD3<Float>(pose.rootTranslation)
    return transforms
}

/// The joint transforms of one frame of a baked clip.
func jointTransforms(of clip: BakedClip, frame: Int, joints: [String], rest: [Transform]) -> [Transform] {
    var transforms = rest
    for (i, joint) in joints.enumerated() {
        if let q = clip.rotations[joint]?[frame] { transforms[i].rotation = simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]) }
    }
    transforms[0].translation += SIMD3<Float>(clip.rootTranslation[frame])
    return transforms
}
```

Loading and posing, with `meta` the metadata decoded by your own types (`files.motion` and `joints[].name` are all this needs), `folder` the folder that holds it, `rig` the figure's `ModelEntity` and `bakedURL` your baked file:

```swift
let decoder = JSONDecoder()
let examples = try decoder.decode(MotionFile.self, from: Data(contentsOf: folder.appending(path: meta.files.motion)))
let baked = try decoder.decode(BakedFile.self, from: Data(contentsOf: bakedURL))
let restTransforms = rig.jointTransforms                        // before anything played
let joints = meta.joints.map(\.name)                            // in the order of rig.jointNames

let pose = baked.poses[name]!                                   // a pose by its name
rig.jointTransforms = jointTransforms(of: pose, joints: joints, rest: restTransforms)

// a clip of baked.clips: on every update, the frame its clock has reached (elapsed in seconds; wrap it by
// clip.duration for a loop)
let frame = min(Int((elapsed * Double(clip.fps)).rounded()), clip.frames - 1)
rig.jointTransforms = jointTransforms(of: clip, frame: frame, joints: joints, rest: restTransforms)
```

A clip of the metadata plays from its USDZ as well (Animation) and ships its frames as a compact file (Compact clip files); the baked frames are for clips of your own, which have no USDZ in the app, or for an app that sets every frame itself. Turning the named angles of a motion file into joint rotations in Swift is the app's to write: the rules are those of Your own poses and clips and of Equipment, with `Rig.solve`, `Holds` and `Motion.sample` (`pipeline/pose.py`; `sample` and `playClip` in `viewer/src/engine/keys.ts` in the reference runtime) as the references. A port tests itself against `human-muscle-rig.ports.json` step by step, as `viewer/src/engine/port.test.ts` tests the reference runtime (Testing a port), and as `viewer/src/engine/motionfile.test.ts` and `keys.test.ts` do with the examples: every pose gives the metadata's `rotations` and `rootTranslation`, and the keys of every clip its baked frames, each frame of them sampled and placed.

**From the viewer.** The viewer (`pnpm viewer` in a clone) poses the figure by hand. Its Joints tab sets the named angles within their limits, chooses what each anchor is held on (the floor, a pin where the anchor is, a prop of the setup on stage) and which legs bend to their held feet (`reach`), and places the figure by them as the pipeline places a frame, the feet of a leg that reaches pinned where they stand. "Save file" in its Joints tab writes the pose into a motion file in the public form, into the file opened there if there is one: every joint by its own name to 0.01°, with its `setup`, `hold` and `reach`. Its Clips tab makes a clip of own poses as keys: each added at its time with the `hold` (pins included) and `reach` it keeps, written on the key; the keys listed, retimed, moved, removed or marked `pass`, each gone to as an own pose and put back after a change; with the clip's `loop` and `setup`. It plays the clip as `playClip` plays one of a file, and "Save file" writes it with the poses made for its keys (`<clip>_1`, …, every joint by its own name) into the open file or a new one. "Open file", beside it, shows the poses and clips of a motion file beside the examples, placed and played by the reference runtime (`viewer/src/engine/motionfile.ts`), and "Start from" takes any of them, or of the examples, over as the pose to edit. To have a folder of motion files listed beside the examples whenever the viewer starts, name it in `VIEWER_LIBRARY` (several separated as `PATH` is; by default `build/library/`, and without one the repository's own files, `motion/`), as in `VIEWER_LIBRARY=~/my-moves pnpm viewer`. A file's poses are placed when first shown and a clip's frames when it is first played, with a bar for a wait of more than a second; those of `motion/` lie baked beside their files (`node tools/bake-motion.mjs`) and play at once. There `base` builds on the examples as they ship, every joint by its own name, so a twin or chain written over a joint the example sets adds to it: name the joint itself (`shin_r`) to replace it. `pipeline motion` builds on `rig/motion/` as written, where some examples set twins. `hang` is the pipeline's; the viewer shows such a limb by the angles written. A saved file is one `pipeline motion` takes as it is, to bake and check.

**Your own files.** In a checkout of this repository with the model built (`pipeline all`):

```sh
uv run python -m pipeline motion my-poses.json             # a motion file, or a folder of them
uv run python -m pipeline motion my-poses.json --blender   # with renders
```

reads the files on top of the examples as `rig/motion/` writes them, so a pose may start from an example by `base` and a clip may name one in its keys; a name in your files replaces the example's. It bakes your poses and clips on the built model and runs the checks that apply to them, on both models: range of motion, deformation, structures stay apart, broad muscles lie close, limbs out of the trunk, anchors and props, the grip on a bar (the bar within 30° of the line of the hand it lies along, a held hand sliding at most 5 mm along it), the stance and the balance (Equipment), see-through, the lighter surface following the full one, and the stretch of your poses and clips (their mirror images included; no muscle path beyond the bounds of the build, no jump between frames). A clip's frames are judged as poses are, by the same limits, and see-through counts the rays from the views an app gives, from 15° below to 60° above ([ADR 36](adr/36-limits-by-what-shows.md)). It prints PASS or FAIL for each and exits non-zero on a failure; a failure names its value, the limit, the pose or clip frame and the place (the structure, the anchor or the foot). The release files do not change; the results go to `build/motion/<name of the folder, or of the file without its extension>/` (`--out` names another folder):

| File | Content |
|---|---|
| `baked.json` | your poses in the form of the metadata's `poses`; your clips in the form of its `clips` with their frames, `rotations` per joint (a quaternion for each frame) and `rootTranslation` per frame; the setups they use; your places (`anchors`) in the form of the metadata's anchors. For an app without a solver (`BakedFile` in Swift). |
| `motion.json` | your poses and clips resolved as the examples are, with your places as written |
| `human-muscle-rig.clip.<clip>.usdz`, `.json.deflate` | each clip as a USDZ and as a compact file, as in the release |
| `renders/` | with `--blender`: each pose, and each clip at its `checkAt` times or else at its keys, on both models |
| `report.json` | the checks |

Not yet possible in a file of your own: a flat palm on a parallette bar (as a cylinder it holds the palm on a line), `hop` or `lift` with holds, a limb that bends to a place held on the body (a hand held on the body is met by the pose's angles), and a flight that travels in directions its landing leaves free (it lands there where it took off). `hang` is computed by the pipeline only (the runtime's `sample` plays `pass`), and the files of a new setup are not written. Places of your own (`anchors`) are possible since 2026-11-26, hands and feet that leave their place within a clip (`letGo`) since 2026-11-29, a clip pinned from its first key where its pose's hold puts it and one that lets go of everything and flies since 2026-12-02, a pose or key placed by gravity (`plumb`) since 2026-12-04, and a ring that moves while it is held since 2026-12-04.

## Limits of a pose

What a body can take is data in the metadata, in three parts: the range of each rotation (`joints[].limits`), what the rotations leave each other (`jointRules`) and how far the body's parts may lie in each other (`contact`). A pose is one that a body can take when it breaks none of them; each is asked by itself, and a rule only ever takes away from the ranges. `limit` is as far as a very flexible person goes, `easy` as far as the joints go by themselves. The numbers and their sources: [ADR 22](adr/22-pose-space-and-combined-limits.md).

The checks hold every shipped pose and clip frame to all three, and `pipeline motion` every pose and frame of a file. The rig itself stops nothing: a posing interface asks. `Together` in `viewer/src/engine/limits.ts` is the reference runtime (`outside(angles)`: what a pose breaks and by how much; `room(joint, rotation, angles)`: how far one rotation may go with the others as they are); `limits` in the port data tests a port (Testing a port).

**The rules.** Each entry of `jointRules.rules` has a `name` and holds for the joints it names (one entry for each side, one for each joint of a chain):

| `name` | What it says |
|---|---|
| `hamstrings` | A straight knee holds the thigh back: flexion to 140 (easy 90), 0.75 more for each degree the knee bends |
| `rectus_femoris` | A thigh held back stops the bend of the knee: 1.6 less for each degree |
| `hip_extension` | The thigh goes back 30 (easy 15), and to 55 only where it opens to the side and turns out |
| `hip_abduction` | The leg goes 55 (easy 40) to the side, further with the hip bent (the pelvis tipped forward) or the leg turned out |
| `hip_adduction`, `hip_rotation` | How far the thigh is drawn in and turned, by its flexion |
| `knee_rotation` | A straight knee is locked; it turns to −30 and 40 from a bend of 30 on |
| `calf` | A straight knee holds the foot down: 30 (easy 8) up, 0.7 more for each degree of bend |
| `belly` | The thigh stops at the belly at 145, earlier with a rounded trunk, later beside it |
| `arm_lift`, `arm_turn` | How far the arm goes in each direction, and how far it turns there |
| `triceps` | A raised arm holds the elbow back |
| `blade_up`, `blade_shrug`, `blade_forward` | The shoulder blade under a raised arm: its own turn and the rhythm's together within 60, no pulling down, no pushing forward |
| `shoulder_shrug` | The blade gliding up and the shoulder drawn up share one way: 30 (easy 15) together |
| `wrist`, `fist`, `fingers_back` | The wrist's two bends share an oval; closed fingers take away its flexion, a wrist bent back the fingers' way back |
| `spine_turn`, `neck_turn` | Side bend and turn of each joint share an oval, which shrinks as trunk or neck bend |

A rule has `parts`. A part has `of`, a sum of named rotations (`{"thigh_r.flexion": 1}`: the angle times its weight, summed), and up to two ends, `min` and `max`. An end is a list of tables whose values add up. A table gives `limit` and, where the rule has one, `easy`, read off by the sums in `by` at the entries of `at`: with no `by` the value itself; with one, straight lines between the entries, the first and the last value beyond them; with two (`arm_turn`), rows by the first and columns by the second.

- One part: the sum lies between its ends. With `until`, the rule is not asked once the sum has reached it (an arm straight up points nowhere to the side). With `period`, the sum is taken round the circle, at the turn nearest to the middle of its ends.
- Several parts share an oval: each value over the end on its side of 0, squared, adds up to 1 at most.

**The arm's own angles.** An arm's four rotations give the same position in many ways, so the rules take it by where it points: `upper_arm_r.lift`, `.plane`, `.turn` and `.rhythm` in `of` and `by`, in degrees. `jointRules.arms` has two unit vectors for each upper arm in the rest pose: `bone`, along the arm, and `fore`, where the forearm points when the elbow bends 90. Turn both by the arm's named rotations (`q` of Posing the figure, before the shoulder rhythm: the direction against the chest) to `u` and `f`; for the left arm change the sign of their `x`. Then

```
lift  = acos(-u.y)                              0 hanging, 90 level, 180 overhead
plane = atan2(u.z, -u.x)                        0 out to the side, 90 forward, -90 behind, 135 across the chest
h     = normalize(u.z, 0, -u.x)                 level, square to the arm; (0, 0, 1) and plane 0 where the arm hangs straight down or stands straight up
turn  = atan2(dot(f, cross(u, h)), dot(f, h))   0 with the bent forearm level, outward positive
rhythm                                          what the shoulder rhythm turns the blade up (Posing the figure)
```

**Contact.** `contact.shapes` are capsules: a line between two `ends` (rest pose, model space) with a `radius`, carried by a `joint`. `contact.pairs` lists which of them are asked and how many metres (`overlap`) two may lie in each other: the sum of their radii less the distance between their lines. They are fitted to each body so that the overlap is how deep the limb lies in it, to about 1 cm for the arm and 2 for the palm and the thigh, and a posing interface can let a hand slide along the body by them. What is not listed is not asked: neighbours along a limb or the trunk, the upper arm against the chest's middle, the thigh against the pelvis. How deep a limb lies in the surface itself only the pipeline measures ("limbs out of the trunk").

**Using them.** Let a rotation go as far as `room` says and no pose outside arises. The viewer does: a slider shows the part of its range that the others leave, a drag stops there. A pose that comes from elsewhere and lies outside is shown, and its rotations move only towards the inside.

### What the surface does not hold

Within the limits a pose can still show a fold or lose the volume of a muscle; these places are known, measured by `pipeline space` (the map, [ADR 22](adr/22-pose-space-and-combined-limits.md)) and in the examples.

| Where | What shows | Numbers | ADR |
|---|---|---|---|
| Arm at the far corners | The pectoral's clavicular head loses its volume with the arm raised and laid across, the posterior deltoid with the arm far behind and turned out; an arm across the chest with the blade turned as well sinks into the breast muscle. | 5 % of random poses of the arm within the limits lose a muscle's volume, none shows holes; at the farthest corners up to 0.184 % of the rays see through (limit 0.16) and an upper arm lies up to 48 mm in the chest. | [22](adr/22-pose-space-and-combined-limits.md), [35](adr/35-shoulder-range-corners.md) |
| Arms hanging beside a bent trunk | Arms at rest follow the chest into the hip as the trunk bends to the side; `hang` lets them rest on the flank. | Past 20° over the chain a forearm lies more than 12 mm in the hip, 26 at most. | [22](adr/22-pose-space-and-combined-limits.md) |
| Arm out to the side and back | From a V overhead round the side to behind the back a clip holds. Over the top instead (`flexion` from 170 through 180 to -125, the arms 30° out) the stretch jumps between two frames at the top, where the shoulder has turned nearly half round from rest. | Round the side at most 0.058 % of the rays see through; over the top the stretch of the posterior deltoid jumps 0.40, that of teres major 0.34. | [35](adr/35-shoulder-range-corners.md), [36](adr/36-limits-by-what-shows.md), [38](adr/38-shoulder-extension-behind-the-body.md) |
| Arm behind the body | `flexion` reaches -130: a German hang there looks right with the skin on; without it the front of the deltoid folds and the head of the humerus shows. A shoulder with the blade held still goes back 91 ± 10; the rest is the blade tipping forward, which this rig's blade cannot, so the arm takes it. Past about -107 the rhythm turns the blade back up (27° at -130). | The German hang at -130: see-through 0.090 % (limit 0.16 %), the posterior deltoid 0.35 of its volume. | [38](adr/38-shoulder-extension-behind-the-body.md) |
| Hip bent deep and turned in | `hip_rotation` leaves 20° in at 150° of flexion and 38 at 120; tensor fasciae latae goes with the iliotibial tract and loses volume towards that corner. | Bent 90° and turned 40° in it keeps 0.46 of its volume; past the rule 0.30 turned 60° in, and 0.35 bent 150° and turned 45° in. | [31](adr/31-knee-fold-hip-crease-and-hip-internal-rotation.md), [39](adr/39-wrist-extension-to-115-degrees-and-hip-ranges.md) |
| Knee bent all the way | The calf lies in the back of the thigh at 160°: neighbours along a limb are not asked for contact. | | [31](adr/31-knee-fold-hip-crease-and-hip-internal-rotation.md) |
| Deep bends | The crease of the hip, the fold where the calf is handed from thigh to shin, the armpit and ribs under the shoulder blade fold tissue no view shows; since a clip's frames are judged as poses ([ADR 36](adr/36-limits-by-what-shows.md)), a squat to thighs level (hips 122°, knees 117.5°) passes as a clip (0.91 % of the triangles flipped against 2 %, crossings 2.00 % against 3.5 %, the lighter model 1.22 % against 2.4 %), and so does hanging from a bar with both hips bent 125° and both knees 130°; with the knees at 145° up to 0.21 % of the rays see through at thighs and collarbone (limit 0.16). Popliteus keeps its volume (0.84 with the knee bent 160°). Arms at 180° with the elbows at 120° flip 0.84 %; ribs come through the intercostals up to 11.6 mm. | | [9](adr/09-shoulder-weights-and-body.md), [17](adr/17-reach-solving-and-stance-check.md), [25](adr/25-hip-crease-fold.md), [31](adr/31-knee-fold-hip-crease-and-hip-internal-rotation.md) |
| Several limbs at once | The map measures one limb; shares of the whole body (deformation, crossings, see-through) add where several move, so two arms and two legs each at the worst corner of their ranges fail the 2 % of a pose although each passes alone (the squat does). | Worst corner of the leg 0.60 % flipped at `easy`, of the arm 0.99 %. | [22](adr/22-pose-space-and-combined-limits.md) |
| Balance on a bar or ring | What holds the figure answers gravity at its places and holds no turn: two hands on a level bar or on rings carry the centre of mass within 75 mm of the upright plane through the hands (on rings through the tops of the straps), one hand on its plumb line. A clip's frame may lie further off only where its movement carries it, timed as gravity would: the chin-up hang swings through ±20° in about 1.1 s from end to end. Not counted: the small turn a fist holds on a bar, how far friction holds on the floor or a wall. | A level hang face down with the arms 90° behind the trunk hangs 360 mm off, with them 46° behind on the plane; the swing in 1.3 s lies 97 mm off as it moves. | [41](adr/41-balance-on-equipment-at-rest-and-moving.md) |
| Reaching and holds | A limb that cannot reach its held place says so: the pipeline stops and names the limb, the place and the pose or clip frame (more than 5 mm off, or 3° off the turn it keeps), and `Holds.pose`, `clipFrames` throw the same. A hand on a line keeps its angle to it and may roll; the palm is as flat as the pose lays it. `lift` cannot be combined with `hold`. | A pike with the feet on a 45 cm box: the sole would have to roll 24°; it stops with "ball_r ends 30.6 mm off its target within the limits". | [17](adr/17-reach-solving-and-stance-check.md), [27](adr/27-arm-reach-solver.md) |
| Not possible yet | Rings and a flat palm on a parallette bar; the elbows high above a bar in a narrow grip: with the palms 40 cm apart and the bar 15 cm below the shoulders they stop 11 to 14 cm above it, by the arm's reach and not the wrist's (with the palms 56 cm apart they reach the shoulders' height closed, `tests/data/shoulder_behind.yaml`, and 19 to 21 cm above the bar in the false grip or on the heel of the palm, `deviation` within 40); fingers that wrap over the bar in the false grip (the palm is one bone); a limb crossing another (not judged); a hand held on the body is met by angles alone; a figure lying on the floor that holds another place as well rests by that rule, not by rolling; fingers and thumb are left out of the map. | | [20](adr/20-balance.md), [28](adr/28-skin-anchors-and-limb-on-limb-holds.md), [30](adr/30-hands-on-a-bar.md), [38](adr/38-shoulder-extension-behind-the-body.md), [39](adr/39-wrist-extension-to-115-degrees-and-hip-ranges.md) |

## Equipment

A clip or a pose can be performed on equipment, or held on the floor by more than its lowest point. The shipped examples are a pull-up bar, a push-up, a wall sit, a glute bridge, a half-kneeling stretch, a squat on planted feet, a flag on a pole, and a hang and a support on rings; boxes and cylinders also describe parallettes or a box. It then names a `setup`, and `setups` lists its props and the files that hold them:

```json
"setups": {"pullup_bar": {
  "files": {"glb": "human-muscle-rig.setup.pullup_bar.glb", "usdz": "human-muscle-rig.setup.pullup_bar.usdz"},
  "props": [
    {"id": "bar", "kind": "cylinder", "at": [0.0, 2.3, 0.0], "axis": "x", "radius": 0.014, "length": 1.2, "finish": "steel"},
    {"id": "post_r", "kind": "cylinder", "at": [-0.64, 1.195, 0.0], "axis": "y", "radius": 0.0375, "length": 2.39, "finish": "steel", "edge": 0.0375},
    {"id": "collar_r", "kind": "cylinder", "at": [-0.64, 2.3, 0.0], "axis": "y", "radius": 0.044, "length": 0.06, "finish": "steel", "edge": 0.004}
  ]}}
```

(and the same post and collar on the left).

Each setup is a small static file next to the model (paths relative to the metadata): load it instead of writing drawing code. A GLB holds a node named after the setup with one child per prop, named by its `id`; a USDZ holds `/Setup` with one mesh per prop, also named by `id`. Both are in the figure's world (metres, +Y up, +Z front, the floor at y = 0), in the materials of what each prop is made of, named by it (`steel`, `wood_deep`; How a prop looks, below), with normals, no texture and no animation. Each prop's mesh is centred on its own origin and placed by a translation (`at`), so you can also pick a prop by its id and move it alone; one that is not drawn has an empty node there. A ring's node stands at its `at` and holds two meshes, `ring` and `strap`, as the ring hangs when nothing holds it; where a hand holds it, set their transforms each frame (Rings, below). A band's node stands at its `at` and is empty: draw the strand each frame (A band, below), or nothing shows.

To place a setup, add it as a sibling of the figure (a GLB scene, a USDZ entity) under the node that carries the figure, with no transform: the root translation of a clip or pose already puts the figure where the props are. When you move the figure as a whole, move the setup with it. Show the setup that the playing clip or shown pose names and hide the others; a clip or pose without `setup` needs only the floor.

A prop is a `box` (`size` along x, y and z) or a `cylinder` (`radius`, `length`, lying along the model axis `axis`), centred at `at`, or a `ring` that hangs on a strap of `strap` metres from the point `at`, `radius` to the middle of its tube, whose own radius is `tube`, or a `band`, a round strand from the point `at` to the point of the anchor `anchor`, `length` long at rest, stretched at most to `longest`, `radius` thick at rest. A kind your app does not know can be left out: the figure is placed without it, as the root translation is baked. The metadata describes the same shapes as the files do, for apps that need the numbers: for collisions, or for anchors that sit on a prop (a hold names it by `id`).

The root translation of such a clip or pose, and the root's rotation where the holds turned the figure, already put it where it belongs, so playing it needs nothing new. What they were solved from is listed as well, for apps that pose by hand:

- `anchors` names places on the body. With `joint` and `offset` an anchor is a point that moves with that joint: `offset` metres from it in the rest pose (`palm_r`: the middle of a bar in the closed right hand; `palm_heel_r`: the middle of a bar under the heel of the palm, a hand on top of it; `false_grip_r`: the middle of a bar in the crease of the wrist flexed over it; `flat_palm_r`: the middle of the open hand on the floor; `palm`, `palm_heel` and `false_grip` also have `along`, the line of the hand a bar or a ring's tube lies along, and `back`, the direction out of the back of the hand, unit vectors in the rest pose that turn with the joint; `ball_r`: the ball of the foot; `knee_r`: the front of the knee; `heel_r`: the underside of the heel). `region` lists joints; the surface bound mostly to them is what lies against the prop. An anchor with a region and no point rests on a plane with whatever part of the region reaches furthest (`toes_r`, `upper_back`, `back`, `hips_front`). With `within` as well, it is the part of the region within that many metres of the point in the rest pose that rests on a plane, so that `heel_r` stands on the floor with its underside and leans on a wall with its back; on a point, a line or as a pin the point is held. A foot is flat on the floor when `heel` and `ball` both are.
- Places a figure sits, kneels or lies on (2026-11-26), each a point on the skin with `within` and a `facing`, the unit direction in the rest pose in which the skin there faces out of the body: `seat_r` and `seat_l`, the sit bones (on `pelvis`, a twin for each side); `forearm_r`, the ulnar border of the forearm; `foot_edge_r`, the outer edge of the foot; `shin_r`, the front of the shin; `instep_r`, the top of the foot; `ankle_r`, the outer ankle; `forehead`; `hand_back_r`, the back of the hand; `fist_r`, the knuckles of a closed fist. Hold a seated figure by its seat and heels, a kneeling one by its knees, shins or insteps, one on its side by the edge of its foot and its forearm: the placement turns the figure until they all rest on the floor.
- `crown` (2026-12-02), the top of the head on the midline, which a headstand rests on, held on the floor with the palms; and `upper_arm_back_r` and `upper_arm_back_l`, the back of the upper arm 60 % of the way to the elbow, which a knee rests on in a tripod headstand: `{"kind": "body", "anchor": "upper_arm_back_r"}` for `knee_r`.
- `hold` on a pose, and `holds` on a clip (a list of `{time, hold}`, each applying from its time on), say by anchor where it is held: `{"kind": "line", "prop": "bar", "point": [...], "axis": [...]}` keeps it on the line through `point` along `axis`, free to slide along it; `point` at that point; `plane` on the plane through `point` with `normal` (a region rests on it with its furthest part); `pin` where it was when the hold began; `{"kind": "body", "anchor": "knee_l"}` on another place of the same body (a hand on a foot, an ankle on a knee). `prop` is the prop the target lies on, or `floor`. A hold on the body moves nothing: placement leaves it out, and the pose meets it by its angles (the build and `pipeline motion` report how far off it is: the held point at most 5 mm from the surface of the place it is held on, the held tissue at most 15 mm under that surface along the place's `facing`, and the two places facing each other).

To keep a figure on its holds while you change its joints, move the root, and turn it where a translation is not enough, so that the anchors return to their targets. `placement` in `pipeline/placing.py` is the reference; `viewer/src/engine/holds.ts` does the same at runtime (`Holds.placement` for a frame, `clipFrames` in `viewer/src/engine/clipframes.ts` for a clip with its pins) and a test holds it to the pipeline, so you can port it as it is. Per frame, with your joint rotations and the root at zero translation:

1. For every held anchor take its position `p` (forward kinematics; a region on a plane: its vertex furthest along `-normal`, of all its vertices, or with `within` of those that lie that close to the point in the rest pose), the target's `point` `c`, and its projector `M`: the identity for a `point` or a `pin` (the anchor's place in the frame its hold began), `I - a·aᵀ` for a `line` along `axis` a, `n·nᵀ` for a `plane` with `normal` n.
2. Weights: `s = 1` for every anchor, except where some anchors are held by limbs that reach (`reach`, below) and others not: those of the limbs then count `s = 10⁻³`, so that the root meets the holds no limb reaches and the limbs make up the rest. Translation: `A = Σ s² M`, `T = T_prev + A⁺ (Σ s² M (c - p) - A·T_prev)`, with `A⁺` the pseudo-inverse, so that directions no hold fixes keep the previous frame's value.
3. If every residual `r = s M (p + T - c)` is under 1 µm times the smallest `s`, done. Otherwise turn the figure about the root joint `o`: let `C` be the matrix of `w ↦ w × (p - o)` for each anchor, `F = A⁺ Σ s² M·C` and `J = s M (C - F)`; stack `J` and `r` over the anchors, take the least-squares step `w = -J⁺ r`, pre-multiply the root's rotation by the rotation vector `w` (world axes), recompute `p` and `T`, and repeat until every residual is met as above or `|w|` under 10⁻¹², or the worst residual comes no closer (then keep the step before; 50 steps at most). Start every frame from the previous frame's turn.

**Lying on the floor.** A pose or clip frame held by `body` alone on the floor (the whole surface; on a box's top alike) lies down to rest instead of the steps above. `rest` in `pipeline/placing.py` is the reference, `Holds.rest` in `viewer/src/engine/holds.ts` does the same, the roll in `viewer/src/engine/lying.ts` (`Holds.placement` takes this way for such a hold) and a test holds it to the pipeline. Per frame, from the frame's own rotations (never the turn of the frame before) and the root at the translation `T_prev` of the frame before (zero at first):

1. Pose every vertex of `body` and the centre of mass `c`: the sum over the metadata's `masses` of `share · (R_joint · offset + p_joint)`. Move the figure down until its lowest vertex lies on the plane.
2. What touches: every vertex within 1 µm of the plane. If `c` seen from above lies within the convex hull of what touches, it rests.
3. Otherwise take the point `p` of that hull nearest `c` seen from above, and `h` the level unit direction from `p` towards `c` (where `p` lies within an edge, square to the edge). The figure rolls about the level axis `Y × h` through `p`: of the vertices that do not touch and lie beyond it (`u = (v − p) · h > 0`), the one with the least `atan2(height above the plane, u)` comes down first; turn the figure by that angle, set its lowest vertex back on the plane, and go to 2 (100 rolls at most; a figure on its back, front or side rests within ten).
4. The root's turn is the rotation rolled, applied on top of the root's rotation as above; the root keeps x and z of `T_prev` and takes the height that leaves the lowest vertex on the plane.

Worked out from the frame's own tilt, the same pose rests the same way in every frame, so a looping clip closes. `supine_rest`, `crunch_top` and the clip `crunch` lie on their backs so. A figure held by `body` and another place keeps the steps above. Without `masses` (metadata before 2026-11-28) `Holds` sets the figure on its lowest point.

Holds that the whole figure cannot meet by turning and moving stay unmet: the pose has to fit them. Hands and feet pinned at once, for instance, hold only while the pose keeps the distance from hands to feet, and between two keys interpolated joint by joint it drifts (in `push_up` by up to 1.8 mm at each pin). Feet and hands meet their holds exactly where the limbs reach.

**Limbs that reach.** A pose or a key of a motion file may name legs and arms in `reach` (Motion files): a leg by its thigh, an arm by its upper arm, the joint the shoulder rhythm drives (`drivers.shoulder_rhythm.arm`). After the placement above, with the root where it put it, each bends to its held places: thigh, shin and foot to the leg's `heel` and `ball`, the sole flat; upper arm, forearm, its twist (`radius`) and hand to the one anchor of the hand that the hold holds (`flat_palm`, `palm`, `palm_heel` or `false_grip`), the hand keeping its turn as the hold asks. Each takes the angles nearest to the frame's own at which its targets are met. The pipeline bakes the result into the clip's and pose's rotations, so the metadata lists the holds but not `reach`, which the examples' motion file (`files.motion`) gives; `reach` and `settle` in `pipeline/limbs.py` are the reference, `Holds` in `viewer/src/engine/holds.ts` does the same, the limbs in `viewer/src/engine/limbs.ts` (`Holds.pose` and `clipFrames` take them) and a test holds it to the pipeline. Per frame and limb:

1. The angles `θ₀` of the limb's joints, read back from the frame's rotations (`Rig.decompose`: the exact solution, one within the limits first, or the nearest, from the rest pose). An arm's upper arm is read together with the turn of the shoulder girdle that its own rotation takes back (the joints between the trunk and the arm, as in Shoulder rhythm, `G` their rotations multiplied): `decompose(G · q)`; the girdle keeps the turn the frame gives it, and the arm's rotation is set back as `G⁻¹ · compose(θ)`. Bounds: each angle's `limit`; for a leg also the shin's `rotation` times `min(1, max(0, flexion) / 90)` (a straight knee does not turn), and the knee's flexion at least `min(0, θ₀)` (nearly straight, bending either way would shorten the leg).
2. Targets: the held places as in step 1 above (on a plane the heel rests with its underside). A leg's sole: with `s` the unit direction across it at rest, `Y × (ball − heel)` with the rest points' heights dropped, `R s` (`R` the foot's world rotation) lies in the plane where the heel or ball is held on one (`n · R s = 0`); held on points (pins), `R s` keeps the direction it had in the frame the hold began. An arm's hand keeps directions: each a direction `u` in the hand's frame that stays along a world direction `v` (residual `R u − v`, `R` the hand's world rotation). Held on a line (a bar), `v` is the line's axis and `u` the axis as the hand has it where the hold begins: the hand may roll about the bar but not turn off it. Held on a plane it is not pinned to (a pose shown by itself), the plane's normal as the hand has it: the palm keeps its tilt and may turn about the normal. Held on a point, a pin or pinned in a clip (below): the hand's x and y axes, its whole turn. On a ring, none: the ring turns with the hand (Rings). The hold does not say which way a palm faces: the pose lays it flat, and the arm keeps it so.
3. From `θ = θ₀` clamped to its bounds, at most 30 times: the residuals `r` (`M (p − c)` of the held places, then the sole's or the hand's), and their derivatives `J` by the angles in radians: rotation `k` of joint `j` turns about `ω = R_parent(j) · (the rotations of j before k) · axis_k` (for an arm's upper arm `R_parent · G⁻¹ · …`) through the joint's world position `o`, moving a point by `ω × (p − o)` and a direction `d` by `ω × d`. With `d = θ₀ − θ` in radians, the step is `d + J⁺ (−r − J d)`, `J⁺` the least-squares solution of smallest norm (singular values under 10⁻⁹ of the largest dropped): it meets the targets to first order and goes the rest of the way towards `θ₀`. An angle the step would take past a bound is set to the bound and the others solved again. Where the step turns an angle by more than 0.2 rad, or leaves `|r|` above both its value before and 10⁻³, take instead the step for `r/2` and `d/2` (the bounds as they are), and so on, 12 times at most; if none of them does, stop. Stop once no angle moves by 10⁻¹⁰ rad.
4. Set the limb's rotations from `θ`, and its in-between joints from them.
5. Where a limb ends more than 0.1 mm off a target (a straight leg that the placement left too far from its pinned foot), solve the root and the limbs together: the unknowns are a turn of the figure on top of the placement's (a rotation vector, its derivatives taken as at none), and a translation from the placement's root translation, both towards none, and the angles of every limb, towards `θ₀`; the rows are those of every limb (the turn moving each point and direction as a rotation about its centre `c` does, the translation the points) and those of every hold no limb reaches. Take the same steps, a metre of translation counting as a radian, from the angles the limbs reached alone. The centre is the root joint `o` unless the holds leave the figure a turn free. With the frame's own rotations placed, stack for each held place of the limbs and of the holds no limb reaches, taken on its target (`p − M (p − c_t)`, `c_t` the target's point: a pin's point), the rows `M [−[p − o]ₓ | I]` (`[a]ₓ b = a × b`), for each direction `v` a hand or sole keeps `[−[v]ₓ | 0]`, and for a sole on a plane `[(R s × n)ᵀ | 0]`. The moves `(w, t)` this matrix of six columns sends to none (singular values under 10⁻⁹ of the largest dropped) are those the holds leave free. Where there are some and every one turns (their `w` of rank their number; with a translation free as well, no axis is singled out), the centre is `c = o + d`, `d` the least-squares solution of smallest norm of `w × d = −t` over them all: a point on the axis, the line through two hands pinned on a bar, which they roll about. A turn `R` then puts the root translation at `T + R (o − c) − (o − c)` plus the translation. So the figure keeps the placement's turn about that axis, which is the frame before's, and a frame no key moves lies where the one before lay; turned about the root joint, a figure hanging behind the body crept 91 mm off the bar in a held second ([ADR 37](adr/37-pinned-starts-let-go-and-flight-in-clips.md)).
6. A limb that still ends more than 5 mm off a target, or 3° off the turn it keeps, cannot reach: the pipeline (`pipeline motion`, the build) and `Holds.pose` and `clipFrames` stop with an error that names the limb and the place, and the pose or the clip and frame. Before 2026-11-26 such a limb was bent to wherever its steps ended.

In a clip, in the frame a hold begins, the limbs first bend as in the hold before (in the first hold, to its own targets), a hand or foot that the hold takes again, of a limb that reaches, bends onto its target from there (as step 3 above, the root left where it is; a limb that cannot reach it stops the clip as in step 6), and then pins are taken where the anchors are: those the hold pins, and also the heel and ball of every leg and the anchor of every arm that reaches where they are held on a plane or a line. So feet and hands held on the floor or a bar stay where they come down instead of sliding along it, and the placement moves the root after them; soles and hands keep the turn they have there (a hand on a bar its angle to it: in the false grip it rolls over the bar from the hang to the support, `tests/data/muscle_up.yaml`). Heel, ball and hand then stay to the micrometre in every frame (in `squat` to 0.02 mm where the root leaves a straight knee a hair too high for its pins).

**Placed by gravity.** Two hands on one level bar hold the figure's place and leave its turn about the bar free; two hands on rings the turn about the line through them. A pose or key with `plumb` (Motion files) is placed and its limbs bent as above, and then turned as a whole about that axis until its centre of mass lies in the upright plane through it. `plumb` and `plumb_axis` in `pipeline/limbs.py` are the reference (`_plumbed` in `pipeline/anchors.py` for a clip), `Holds.pose` and `clipFrames` take it (`plumb`) and a test holds them to the pipeline. With the frame as placed:

1. The axis. Stack, as in step 5 above, the rows of every held place, of the limbs that reach and of the holds none reaches, each taken on its target, and those of every direction a hand or sole keeps; the moves `(w, t)` the matrix sends to none (singular values under 10⁻⁹ of the largest dropped) are those the holds leave free. Their turns `w` must be of rank 1 (singular values over 10⁻⁶): none is refused ("its holds leave no turn free": hands and feet), and so is more than one (one hand, which turns any way about its grip). The axis `a` is their direction (the first right singular vector), taken with its largest component positive; one within 1° of upright is refused (the floor, a pole). With `s_i = w_i · a` and `m = Σ s_i (w_i, t_i) / Σ s_i²`, the free move that turns once about `a`, each `t_i − s_i t_m` is a translation the holds leave free and has to lie along `a` (two hands on a bar's line may slide along it; one that slides across is refused). The axis passes through `c = o + a × (t_m − (t_m · a) a)`, `o` the root joint.
2. The angle. With `g` the centre of mass (`masses`), `d` the part of `g − c` across `a` and `u` the part of `Y` across `a`, made a unit, the centre of mass goes under the axis where `d · u ≤ 0` (`v = −u`), else over it (`v = u`): `φ = atan2(a · (d × v), d · v)`.
3. The turn. Pre-multiply the root's rotation by `R`, the rotation by `φ` about `a`, and add `R (o − c) − (o − c)` to the root translation. It keeps every held place on its target and every direction a limb keeps, so the limbs stay bent as they are: no second solve and no search, two decompositions of a matrix of six columns, the centre of mass and one rotation.

In a clip, the keys that stop each say whether gravity places them (`plumb` of a clip in the reference data for ports): the frame of such a key turns by its own `φ`, a key that stops without it by none, and every frame between two keys that stop by `(1 − u) φ₁ + u φ₂`, `u = s² (3 − 2s)` and `s` the share of the frames from the one key's frame to the other's (`round(time · fps)`), about its own axis by steps 1 and 3. A frame that turns and whose holds leave no such axis (in the air, one hand let go) stops the clip with an error that names it. Each frame is placed first as above, from the frame before as placed without `plumb`, so a file without it places as before; the viewer's `clipFrames` gives a frame once the key that ends its run is placed.

**Letting go and flying.** `roots` in `pipeline/anchors.py` is the reference and `clipFrames` takes the keys' times (`keys`) for it. Holds of a clip that begin in the same frame begin there in turn, each from where the one before puts the frame. Where a hold lets go of the hand or foot of a limb that still reaches, or a key's `reach` leaves out a limb that reached, that frame bends the limb as in the hold before; in the frames after it, until the next key, each of its joints keeps the turn `d = q_bent · q_own⁻¹` it had there on top of the frame's own rotation, as `slerp(identity, d, 1 − u)` with `u = s² (3 − 2s)` and `s` the share of the time from that frame to the next key, its in-between joints taking their shares. Where a hold only lets go of anchors, or takes anchors again on pins set in that frame, the frame's root is first placed by its own targets and by those of the hold before, both from the frame before; the difference, projected onto the directions of translation the frame's own targets fix (`A⁺A` with `A` the weighted sum of their `fixes`), is added to the root times `1 − u` until the next key. A hold that holds nothing (`{}`) begins a flight: its frame is placed by the hold before; the next hold begins as a clip's first, from that frame's root and turn, and once its limbs that reach are bent (before pins are taken) its root moves by `(I − A⁺A)(a − c)`, `c` the landing frame's centre of mass and `A` the weighted sum of the `fixes` of the landing's targets, so that a body that nothing pushes sideways in the air comes down with its centre of mass above where it left, whatever pose it lands in; in each frame between, at `t` seconds after the takeoff frame and `T` before the landing frame, the turn on the root is `slerp(turn_takeoff, turn_landing, t / T)` and the root translation puts the centre of mass (`masses`) at `a + (b − a) t / T + ½ g t (t − T)`, `a` and `b` the centres of mass of the takeoff and landing frames and `g = (0, −9.81, 0)` m/s².

**The body against props (checked).** The build and `pipeline motion` judge every pose and clip frame on both models, a clip's flight too: a held anchor lies at most 5 mm off its target and the tissue round it at most 5 mm from the prop; the body lies at most 8 mm in a prop or under the floor, 15 mm where a place held on that prop presses in. How deep is measured from both sides: each vertex inside a prop by its distance to the prop's surface, and each prop's solid inside the body, its axis (a cylinder), the middle of its tube (a ring), its edges (a box, a ring's strap), by the line's radius and its distance to the lighter model's surface, whose closed surface stands for both models. So a bar thinner than the gaps between the body's vertices, or through the hand that holds it, is seen too (since 2026-12-03, [ADR 42](adr/42-body-equipment-contact-measured-through-the-body.md)). A failure names the prop and the part: `pose thigh_through_bar: bar into thigh_r by 56.2 mm (limit 8)`.

**The stance (checked).** The build and `pipeline motion` judge every pose and clip frame on both models. A foot is held flat on the floor where its heel and ball are held, each on the floor or by a pin within 5 mm of it. Then heel and ball stay within 5 mm of the floor (the heel by its underside) and within 5 mm of where they were when the foot was first held so, the sole turns at most 3° off level about its length, and, where the feet bear weight, the knee lies at most 100 mm from the line through heel and ball towards the body's middle and 50 mm away from it. Feet held flat bear no weight where the figure rests on the floor alone and its centre of mass (The balance, below) lies at least 10 mm inside the support of the other places held on the floor (their skin within 1 cm of it): seated, leaning back on the hands with the knees fallen to one side, the knees may lie anywhere. The places held count, not everything that touches: the arms of a glute bridge lie on the floor, yet its feet bear weight. A figure held by a prop has its knees judged. A foot that stands on the floor unheld (some part of it within 1 cm) keeps heel and ball within 5 mm of where it came down; in a clip's flight no foot is judged. The knees of a squat to thighs level on feet turned 30° out lie 80 mm inside the feet's lines; the knees of a squat whose knees fell together lay 179 mm inside them.

**The balance (checked).** The build and `pipeline motion` judge every pose and clip frame that rests on the floor alone, once (the lighter model's skin gives what touches it). The centre of mass is the mean of the centres of ten body segments (sixteen with the sides) weighted by their masses, from the table of de Leva 1996 for men in `rig/balance.yaml`, each segment's centre carried by a joint, and the metadata lists them as `masses` (each segment's `share` of the body's mass, the shares summing to 1, the `joint` that carries its centre, and the centre's `offset` from that joint in the rest pose), so a port computes it from them. The support is the convex hull on the floor of the skin's points within 1 cm of it: the soles of a figure that stands, and the hands, knees, shins, feet and seat of one that kneels, sits or leans on its hands, and the back, front or side of one that lies. The centre of mass projected on the floor must lie inside it by at least 10 mm. Not judged: frames in the air (no point within 5 mm of the floor) or in a clip's flight. A figure held by a prop is judged too (since 2026-12-03, [ADR 41](adr/41-balance-on-equipment-at-rest-and-moving.md)): what holds it answers gravity with forces at the places it holds and no turn, each place carrying a share of the weight, so the support is the convex hull, seen from above, of every place that holds it: the skin's points within 1 cm of the floor (where one lies within 5 mm) or of a box's face held (a box's top, a wall) and over that face, not beyond its edges, the held anchor's point on the axis of a bar, and the top of a ring's strap (`at`). Hands closed round bars (`palm`, `false_grip`, `palm_heel`) at heights more than 1 cm apart also hold a turn: where one hand is above the other (a pole) the figure is answered anywhere, else the support stretches without end along the line between them seen from above. A hand closed round a bar and a place held on an upright face of a box more than 1 cm above or below it hold a turn one way: the face pushes the place off it along its normal and the hand pulls the other way, so the support stretches without end along the face's normal where the place lies below the hand, against it where above; a face only pushes. Two hands on one level bar thus carry the centre of mass in the upright plane through the bar, one hand on its plumb line. On a bar or ring the centre of mass may lie at most 75 mm off the support (a support without area, a line or a point, has no inside); on the floor, a box or a wall alone it lies at least 10 mm inside, as before. A clip's frame passes at rest, as it moves or as its momentum carries it: as it moves, the point where the holds have to push takes the centre of mass's place, `c + ((y − c_y)(a − g)_h + (L'_z, −L'_x)) / (a − g)_y` with `a` the centre of mass's acceleration, `g` gravity, `L'` the rate of change of the angular momentum about it per unit of mass (each segment a thin rod of its length) and `y` any height between the lowest and highest place, from second differences of the frames averaged over two frames each side, a clip that does not loop at rest before and after it. Carried by its momentum, the frame counts at its distance inside plus √((h + k)² − h²), where `h` is the centre of mass's height over the lowest place and `k = L² / (2 I g)` the height that the body's turn about the support's nearest edge, as one body, lifts it by: `L` its angular momentum about that edge towards the support and `I` its moment of inertia about it per unit of mass (the same rods, at their speeds from central first differences averaged as above); turning away from the support, the distance at rest. A swing timed as gravity swings it, a quick pass over a bar and a throw onto the hands that carries the body over them pass; a pause or a slow creep off balance fails. The check names the worst frame, its distance and the way out of the support in the body's terms ("in front", "behind", "to the left", "to the right", "towards the head", "towards the feet"): `pose tuck_beside_bar: centre of mass 701.6 mm off what holds it (at most 75 off), towards the feet`. A figure lying on its back, front or side is judged like the others (before 2026-11-28 it was left out); held by `body` alone it has rolled to rest first (above). A pose without `hold` is placed on the floor by its rule and judged on what that leaves touching it; a pose that a clip of the file takes as a key and that has no hold of its own is judged in the clip's frames instead, where the clip's holds place it. A squat of two poses needs a key passed halfway down and up (`pass`, as `squat_50` in the example), with the hips back and the trunk forward: the joints interpolate one by one, and between two poses of round angles the centre of mass passes behind the heels (24 mm at the example's depth). The poses `rest` and `stand` held by heel and ball stand 11.5 mm inside the support: flat soles tilt the rest pose back by 2°, and a pose that leans back further fails.

### How a prop looks

Its shape is what holds and checks know of a prop. Three more words say how it looks, `finish`, `edge` and `bend`, all of them optional. An app that knows none of them draws the plain shapes in one colour and shows the same exercise; the setup files have them drawn, but for a dark scene's colours and the grain of foam. For a setup that comes without files, as those of a motion file do, draw them so:

**`finish`: what it is made of,** a key of the metadata's `finishes` (since 1.1.0). Take `color` (sRGB, 0 to 255), `metalness` and `roughness` into a physically based material; in a dark scene take the colours of `dark` where it has them, so that the figure stays the brightest thing there. `deep` is the colour of what lies back in it. `none` is not drawn: it only marks where a hand or a foot is held (a thin line, or a small box inside a round post, whose upright face holds a palm). Without `finish`, or with a word you do not know, a prop is `plain`.

| Finish | `color` | `deep` | `dark.color` | `dark.deep` | Metalness | Roughness |
|---|---|---|---|---|---|---|
| `plain` | 72, 76, 84 | – | – | – | 0 | 0.8 |
| `steel` | 172, 175, 180 | – | 140, 143, 148 | – | 1 | 0.4 |
| `wood` | 220, 206, 182 | 60, 52, 42 | 126, 111, 90 | 30, 26, 21 | 0 | 0.7 |
| `concrete` | 244, 244, 241 | 150, 151, 151 | 80, 83, 88 | 34, 36, 39 | 0 | 0.95 |
| `padding` | 66, 69, 75 | – | – | – | 0 | 0.6 |
| `foam` | 88, 232, 152 | – | – | – | 0 | 0.85 |
| `rubber` | 72, 76, 84 | – | 118, 122, 130 | – | 0 | 0.9 |
| `textile` | 128, 131, 137 | – | – | – | 0 | 1 |
| `tape` | 128, 131, 137 | – | – | – | 0 | 0.9 |

In Swift, an entry of `finishes` and its material:

```swift
struct Finish: Decodable {
    struct Tones: Decodable { let color: [CGFloat]; let deep: [CGFloat]? }
    let color: [CGFloat]
    let deep: [CGFloat]?
    let dark: Tones?
    let metalness, roughness: Float

    @MainActor func material(deep back: Bool = false, darkScene: Bool = false) -> PhysicallyBasedMaterial {
        let tones = (darkScene ? dark : nil) ?? Tones(color: color, deep: deep)
        let c = ((back ? tones.deep : nil) ?? tones.color).map { $0 / 255 }
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: .init(red: c[0], green: c[1], blue: c[2], alpha: 1))
        material.metallic = .init(floatLiteral: metalness)
        material.roughness = .init(floatLiteral: roughness)
        return material
    }
}
```

Some finishes add to the shape:

- `concrete`, a box, is cast in panels: `ceil(width / 0.9 m)` of them across its wider level side and `ceil(height / 1.3 m)` up, all alike, as thick as the box and 6 mm apart, each a box with its own edges rounded by `edge`. Behind the joints lies a core in `deep`, a box 6 mm smaller than the prop on every side; a single panel has none.
- `wood`, a box whose left and right sides (those square to x) are at least 0.2 m wide and 0.3 to 1.0 m high, has a hand slot in each: a level oblong with round ends, 120 mm long and 34 mm high, its middle 100 mm under the top, flat, in `deep`, 0.4 mm before the side.
- `tape`, a level cylinder, is a flat strip as long as the cylinder, 30 mm wide and as thick as its `radius`, its top along the cylinder's axis.
- `foam` has a grain of beads (below).
- The strap of a ring that has a finish is `textile`.

**`edge`: how round its edges are,** in metres. On a box it is the radius of all twelve edges (in RealityKit the `cornerRadius` of `generateBox`). On a cylinder it rounds the rims of both ends; as much as the cylinder's `radius`, the ends are domes: a cylinder shorter by the radius and a sphere on its end. The lower end of an upright cylinder that stands on the floor (`at` y − `length` / 2 = 0) stays flat. An `edge` of a few millimetres may be left out. Holds, contacts and checks take the prop with its sharp edges, so skin at the very edge of a rounded box may lie over it by up to `edge`.

**`bend`: a bar and its legs of one tube.** A cylinder along x or z with `bend` is a bar whose two ends turn down: its axis runs straight to `bend` before `length` / 2 on either side, then in a quarter circle of the radius `bend` outward and down, and ends upright at ± `length` / 2, `bend` below the bar's height. The tube keeps its `radius` throughout. The legs are upright cylinders with the same `bend`: they stand where the curves come down and are listed up to the bar's height, and with `bend` known they are drawn that much lower (from the floor to `length` − `bend`). A hand holds such a bar on its straight part.

**Metal needs something to reflect.** In RealityKit the scene's image-based light does. In three.js, whose directional lights alone leave metal black, give the metal's material an environment of its own, so that nothing else changes its light: `envMap` from a `PMREMGenerator` over a `RoomEnvironment`, `envMapIntensity` 0.7 (`viewer/src/engine/props.ts`).

**The grain of foam** is hard foam's: beads pressed together until they fill the space between them, without holes. Two maps show it, one of colours and one of normals, both of a tile of 128 mm with 256 pixels a side, repeated; `viewer/src/engine/foam.ts` makes them, the same every time:

1. Random numbers: from `x = 7`, each `x ← (1103515245 · x + 12345) mod 2³¹` gives one, `r = x / 2³¹`.
2. Beads: 24 rows of 24, a little over 5 mm each. Bead `i` of row `j`, row after row, takes four numbers `r₁` to `r₄`. Its middle, counted in beads from the tile's corner, is `(i + 0.5 + (j mod 2) / 2 + 0.35 (2 r₁ − 1), j + 0.5 + 0.35 (2 r₂ − 1))`; its tone is `1 + 0.16 (2 r₃ − 1)`, times 0.12 where `r₄ < 0.15`: a dark bead among the others.
3. Height: at the middle of each pixel, with the tile wrapped round, `d₁ ≤ d₂` are the distances to the two nearest beads' middles in metres, `u = min(1, (d₂ − d₁) / 0.0013)` and `h = u² (3 − 2u)`: 0 at the ground of the groove between two beads, 1 on a bead.
4. Colour: the finish's `color` in linear light, times the nearest bead's tone, times `0.55 + 0.45 h`, back to sRGB. The material's own colour is white.
5. Relief: `0.0006 m · h`, its normal `(−∂x, −∂y, 1)` normalised, from half the difference of the two neighbouring pixels.

Round a cylinder the tile repeats `round(2π · radius / 0.128)` times, along it every 128 mm, and on its ends it lies flat. To check a port, the colour and, as `127.5 + 127.5 n`, the normal at a few pixels (column, row): (0, 0) 88, 231, 151 and 157, 154, 249; (160, 0) 75, 202, 131 and 70, 185, 226; (120, 100) 84, 222, 145 and 165, 128, 249; (40, 0), on a dark bead, 26, 83, 51 and 88, 189, 232.

### Rings

A pair of rings is two props of kind `ring` (the example setup `rings`: 0.5 m apart, 180 mm across inside and 28 mm thick, on straps of 1.1 m from a bar at 3.6 m). A hold on a ring is a `point`: where the ring's tube lies in the hand when its strap is taut, straight below `at` or swung (Motion files), with `tilt`, the degrees the ring leans off its strap towards the back of the hand. The figure is placed on that point as on any; a strap cannot push, so a held ring is always at its strap's length. Held by `palm`, `false_grip` or `palm_heel`, one hand per ring; in a clip a ring is held from the first key to the last by one hand (letting it go would leave it to swing, which is not modelled). Balance on rings is judged as on a bar, each ring carrying at the top of its strap (The balance).

**A ring that moves while it is held:** a key that holds a ring by the same hand at another `swing` or `tilt` than the key before moves it there between the two keys. The hold that the key begins has `from` on the ring's entry, the time of the key before. From then to the hold's own time, the ring's swing (the x and z of its point less those of `at`) and its tilt go from those of the hold before to its own by the keys' ease u = s² (3 − 2s), s the share of that time gone, and its point is where its taut strap holds a ring so swung and leaning (`grip` below): it moves on the sphere about its strap's top, and the hand is held there in every frame, the frame the hold begins included; an arm that reaches a ring keeps nothing of the hand's turn (Limbs that reach, step 2). A passed key does not change that ease: the ring stops at every key. `ring_targets` in `pipeline/anchors.py` is the reference, `ringTargets` in `viewer/src/engine/rings.ts` does the same (`clipFrames` takes the setup's props for it), and the reference data for ports has the clip `rings_move`.

Each frame, for each ring of the setup on show: take the entry of the hold in force that names it (`prop`, with `tilt`; where the ring moves, its tilt in that frame), its anchor's world point `g` (`offset` turned and moved by the anchor's joint) and the anchor's `along` and `back` turned by that joint (`t`, `b`). Let `s` be the unit direction from `g` to `at`; the ring's tube at `g` lies along `τ`, `t` made square to `s`; `k = s × τ`, negated where it points away from `b`; `u = cos(tilt) s + sin(tilt) k` runs from `g` to the ring's middle `g + radius · u`. The strap runs from `at` to `e = g + 2 · radius · u`, its width along `τ`. Set the node `ring` (under the ring's node at `at`) to the rotation whose columns are `u × τ`, `u`, `τ` and the translation `g + radius · u − at`, and `strap` to the rotation whose columns are `d × τ`, `d`, `τ` with `d` the unit direction from `e` to `at`, stretched along y by `|at − e| / strap` (1 within 1 % where the hand is on its target). A ring that nothing holds keeps the file's transforms. The pipeline's `Prop.grip` and `Prop.held` (`pipeline/props.py`) are the reference, `viewer/src/engine/rings.ts` and the RealityKit check (`tools/rkcheck/Sources/Rings.swift`) do the same, and the reference data for ports has the rings of `ring_support` drawn (`rings`, Testing a port). In Swift:

```swift
enum Ring {
    static func grip(top: SIMD3<Float>, strap: Float, radius: Float, swing: SIMD2<Float> = .zero, tilt: Float = 0) -> SIMD3<Float> {
        let phi = tilt * .pi / 180
        let reach = 2 * radius * cos(phi) + (strap * strap - pow(2 * radius * sin(phi), 2)).squareRoot()
        let down = (reach * reach - swing.x * swing.x - swing.y * swing.y).squareRoot()
        return top + SIMD3<Float>(swing.x, -down, swing.y)
    }

    static func held(top: SIMD3<Float>, strap: Float, radius: Float, grip: SIMD3<Float>, along: SIMD3<Float>,
                     back: SIMD3<Float>, tilt: Float) -> (ring: Transform, strap: Transform) {
        let s = normalize(top - grip)
        let tangent = normalize(along - dot(along, s) * s)
        var k = cross(s, tangent)
        if dot(k, back) < 0 { k = -k }
        let phi = tilt * .pi / 180
        let up = cos(phi) * s + sin(phi) * k
        let end = grip + 2 * radius * up
        let alongStrap = normalize(top - end)
        let ringTurn = simd_quatf(simd_float3x3(cross(up, tangent), up, tangent))
        let strapTurn = simd_quatf(simd_float3x3(cross(alongStrap, tangent), alongStrap, tangent))
        return (Transform(scale: .one, rotation: ringTurn, translation: grip + radius * up - top),
                Transform(scale: [1, length(top - end) / strap, 1], rotation: strapTurn, translation: .zero))
    }
}
```

**Checked** ("anchors and props" and "grip on a bar", both models, the build and `pipeline motion`): the body against each ring and strap where the hands put them (into it at most 8 mm, 15 mm where it holds, measured from the body and from the tube's middle and the strap's edges, The body against props), the strap as drawn within 5 mm of its length (longer: it would stretch; shorter: it would have to push), and the hand's line at most 30° off square to the line to the strap's top (its tube along the hand, as on a bar).

### A band

A band is one round strand, taut, from its `at` (on a box or a cylinder of its setup, or on the floor) to the point of a point anchor of the body, named with its side (`instep_r`), such as `{"id": "band", "kind": "band", "at": [-0.08, 2.29, 0.01], "anchor": "instep_r", "length": 1.0, "longest": 2.5, "radius": 0.006}` from the pull-up bar to the right instep, 1 m at rest and 12 mm thick, stretching to 2.5 m; no example has one. It holds nothing: the figure is placed, held and judged as without it, so an app that does not know bands shows the same figure without the band. It belongs to the setup, the same in every frame of a clip.

Each frame, for each band of the setup on show: its free end `e` is the anchor's point (`offset` turned and moved by the anchor's joint); `d = e − at`, its length now `|d|`. Draw it only where `length ≤ |d| ≤ longest` (slack it would sag, beyond `longest` tear; a pose the checks pass is neither): a cylinder of height 1 along y and radius `radius`, centred on its origin, under the band's node, turned from y to `d`, moved by `d / 2` and scaled by `√(length / |d|)` across and `|d|` along (rubber keeps its volume, so it thins as it stretches). `Prop.stretched` (`pipeline/props.py`) is the reference, `viewer/src/engine/bands.ts` and `Rings.swift` do the same, and the reference data for ports has the band of `banded_hang` drawn (`bands`). In Swift:

```swift
enum Band {
    static func drawn(top: SIMD3<Float>, end: SIMD3<Float>, length: Float, longest: Float) -> Transform? {
        let d = end - top
        let now = simd_length(d)
        guard now >= length, now <= longest else { return nil }
        let thin = (length / now).squareRoot()
        return Transform(scale: [thin, now, thin], rotation: simd_quatf(from: [0, 1, 0], to: d / now), translation: d / 2)
    }
}
```

**Checked** ("bands", the build and `pipeline motion`), every pose and clip frame: not slack and not stretched past `longest`; its straight line at most 8 mm inside the body (the lighter model's closed surface, which stands for both; the last 2 cm at the body's end left out, where the lighter surface lies a few mm off the full one's) and at most 8 mm inside a prop or under the floor (the first 2 cm at `at` left out). Refused when the file is read: `longest` not above `length`, `at` off a box, a cylinder and the floor (by more than 1 cm), an anchor that is not a point anchor with its side, a hold on a band. Not modelled: a slack band, loops, a band round something on its way, both ends on the body, an end that slides, the band's pull.

## Testing a port

`human-muscle-rig.ports.json` (`files.ports` of the metadata) is what a port of the pose rules to another language tests itself against without the pipeline: a motion file whose poses and clips use every rule, and the pipeline's result of each step for each of them, so that a difference names the rule it lies in. `viewer/src/engine/port.test.ts` holds the reference runtime to it within 0.01° and 0.1 mm.

| Key | Content |
|---|---|
| `motion` | The input, a motion file in the public form (Motion files): the examples that show a rule as they are, resolved (`plank` turns on hands and feet, `chin_up_hang` hangs on a line, `wall_sit` rests a region on the face of a box, `half_kneeling_stretch` a knee by `within`, `human_flag` holds an upright pole, the squat's legs reach, in `pike` the arms reach, `ring_support` holds rings swung and leaning), and poses and clips made up for the rest: every rotation of every joint at an end of `easy`, by joint and as twins; chains by one angle and by one for each joint; `lift`; `base`; an arm below the shoulder rhythm's start, raised, at its limits and behind the trunk; a hand held at a point; pins, which a pose shown by itself ignores, and a leg that therefore does not bend; a leg that has to bend to reach, and an arm on a bar; a clip with a key passed, `lift` and a hop, one pinned from its first frame whose palms then rest on the floor, one whose legs reach until a key's `reach: []` ends it, one whose arms reach the floor, one whose hands reach a bar, one whose straight legs leave root and limbs to be solved together, and one whose arms reach the end of their range from a bar, root and arms solved together about the bar's line, held still; a hang and a support on a bar placed by gravity, a hang with a band from the bar to a foot, and a clip placed by gravity where its keys stop, a key passed and the last without it. No `hang`: the pipeline alone computes it. |
| `poses` | By pose of `motion`: `angles`, the angles of every joint with twins, chains and `base` spelled out; `solved`, the local rotations of the solve, before placement; `turn`, what the placement turns the root by, on top of its rotation; `rotations` and `rootTranslation`, the result as the metadata's `poses` have it, turned and with the limbs that reach bent; `setup` and `hold`, in the metadata's form; `rings`, by ring of the setup, its nodes `ring` (`translation`, `rotation`) and `strap` (`rotation`, `stretch`) as drawn, and `bands`, by band, its ends `from` and `to` and its `radius` as drawn (Equipment). |
| `clips` | By clip of `motion`: `fps` and `frames`; `lift` and `sampled`, each frame's height above the floor and local rotations as sampled from the keys; `holds` and `reach`, the timelines of its holds (in the metadata's form) and of the limbs that reach, from its keys; `plumb`, where gravity places some keys, the keys that stop, each with whether it does; `turns`, `rotations` and `rootTranslation` of each frame, placed. |
| `surfaces` | The rule for the surface points (below): `vertices` by layer and `floorStep`, and `points`, how many points the floor rule (`floor`) and each anchor that rests on a plane with its surface take. |
| `limits` | What a body can take (Limits of a pose). `poses`: by pose of `motion`, at `limit` and for some also at `easy`, what its `angles` lie outside of, in order: the ranges, the rules, the shapes, each with `rule` (its name, `range` or `contact`), `of` (the rotations, or the two shapes) and `by` (degrees, for shapes metres); `{}` for a pose inside. `room`: for some rotations of some poses the lowest and highest angle with the others as the pose has them. |

Rotations are `[x, y, z, w]`; a joint not listed stays at rest. Feed each step the file's value of the step before: spell out a pose of `motion` and meet `angles` (Motion files); solve `angles` and meet `solved` (Your own poses and clips); place `solved` by `hold`, or on the floor `lift` above it, bend the limbs of its `reach`, turn it by gravity where it has `plumb` and meet `turn`, `rootTranslation` and `rotations` (Equipment); draw the rings and bands of its setup from `rotations`, `rootTranslation` and `hold` and meet `rings` and `bands` (Equipment, Rings and A band). For a clip, sample its keys from the key poses' `solved` and `lift` and meet `lift` and `sampled`; place `sampled` by `holds`, `reach` and `plumb`, or on the floor by `lift`, and meet `turns`, `rootTranslation` and `rotations`.

**Surface points.** The floor rule and an anchor that rests on a plane with its surface (a region without a point, or a point with `within`) take the lowest of a set of surface points, which the file gives by a rule on the GLB instead of listing them. Face, skin and fat, in files of their own, are not among them. In each primitive of `human-muscle-rig.glb` (`layers[].index`), take the first `surfaces.vertices[layer]` vertices (the patches' copies follow them), with their `POSITION`, `JOINTS_0` and `WEIGHTS_0`.

- the floor rule: every `floorStep`-th of them, from the first;
- an anchor: those whose weights on the joints of its `region` add up to more than 0.5, and with `within`, of those the ones nearer than `within` metres to its point at rest (`position` of its joint plus `offset`).

Their numbers are `surfaces.points`. In a pose of your own, take the same points.

**In Swift**, these types read the file with a plain `JSONDecoder` (`MotionFile`, `HoldTarget` and `TimedHold` are those of Motion files). The RealityKit check decodes it with them on every build and holds the joints, rotations, anchors and frames it names to the metadata.

```swift
/// Reference data for ports of the pose rules (`files.ports` of the metadata): a motion file and what the pipeline
/// makes of it, step by step.
struct PortsFile: Codable {
    var motion: MotionFile         // the input: poses and clips that use every rule
    var surfaces: PortSurfaces
    var poses: [String: PortPose]  // by pose of `motion`
    var clips: [String: PortClip]  // by clip of `motion`
    var limits: PortLimits         // what its poses lie outside of ("Limits of a pose")
}

struct PortSurfaces: Codable {
    var vertices: [String: Int]  // by layer: its first vertices in the GLB, those before the patches' copies
    var floorStep: Int           // the floor rule takes every floorStep-th of them, from the first
    var points: [String: Int]    // how many points the floor rule ("floor") and each anchor resting with a surface take
}

struct PortPose: Codable {
    var angles: [String: [String: Double]]  // by joint: twins, chains and base spelled out
    var solved: [String: [Float]]           // local rotations after the solve; a joint not listed stays at rest
    var turn: [Float]                       // the placement's turn, on top of the root's rotation
    var rotations: [String: [Float]]        // the result, as `poses` of the metadata: turned, the limbs that reach bent
    var rootTranslation: [Float]
    var setup: String?
    var hold: [String: HoldTarget]?         // as in the metadata
    var rings: [String: PortRing]?          // by ring of the setup: its nodes as drawn ("Equipment")
    var bands: [String: PortBand]?          // by band of the setup: its ends and radius as drawn ("Equipment")
}

struct PortRing: Codable {
    struct Part: Codable {
        var translation: [Float]?  // from the ring's node, at the prop's `at`; the strap's is none
        var rotation: [Float]      // x, y, z, w
        var stretch: Double?       // the strap's along its length
    }
    var ring: Part
    var strap: Part
}

struct PortBand: Codable {
    var from: [Float]    // its `at`
    var to: [Float]      // its anchor's point
    var radius: Float    // thinned as it stretches
}

struct PortClip: Codable {
    var fps: Int
    var frames: Int
    var lift: [Double]                  // metres above the floor, of each frame (lift and hop)
    var sampled: [String: [[Float]]]    // by joint, each frame as sampled from the keys
    var setup: String?
    var holds: [TimedHold]?
    var reach: [TimedReach]?
    var plumb: [TimedPlumb]?            // the keys that stop, where gravity places some
    var turns: [[Float]]                // of each frame
    var rotations: [String: [[Float]]]  // by joint, each frame placed
    var rootTranslation: [[Float]]      // of each frame
}

struct TimedReach: Codable {
    var time: Double
    var reach: [String]  // thigh and upper arm joints of the limbs that reach, from `time` on
}

struct PortLimits: Codable {
    var poses: [String: [String: [PortBreach]]]  // by pose of `motion` and level (`limit`, `easy`): what it lies outside of
    var room: [PortRoom]
}

struct PortBreach: Codable {
    var rule: String  // the name of a rule, "range" or "contact"
    var of: [String]  // the rotations it is about, or the two shapes
    var by: Double    // how far outside: degrees, for shapes metres
}

struct PortRoom: Codable {
    var pose: String
    var joint: String
    var rotation: String
    var limit: [Double]  // the lowest and the highest angle with the others as the pose has them
    var easy: [Double]
}

struct TimedPlumb: Codable {
    var time: Double
    var plumb: Bool      // whether gravity places the key that stops at `time`
}

let ports = try JSONDecoder().decode(PortsFile.self, from: Data(contentsOf: folder.appending(path: meta.files.ports)))
```

## Roles: activated and stretched

An exercise shows muscles and tendons in roles, several at once, each in its own colour: `drives` (moves the load), `assists` (helps), `holds` (keeps a joint or the trunk still) and `stretched`. Which muscles work is the app's own data: a pose cannot tell. Which ones a pose stretches, the metadata lets you compute (below).

Paint a role like a highlight: its colour into the structure's palette cell, and in the normal view into the cells of its `surface` as well. A structure shows one role; the viewer takes the first of drives, assists, holds, stretched.

**Intensity.** A role may come with an intensity from 0 (barely) to 1 (at its hardest, or stretched far); without one it is 1. The colour runs from the role's light colour at 0 to its full colour at 1, so the darker, the harder used or the further stretched:

```
colour = round(light + (full - light) * intensity)   per channel, sRGB
```

Suggested colours (`viewer/src/engine/roles.ts`). At full intensity they stay apart from each other, from the highlight red and from the muscle grey with full colour vision and both kinds of red-green colour blindness; every colour between light and full stays apart from the highlight, the muscle grey and the bone and tendon colours. The three activation roles share their light colour, so at the same intensity a stronger role is darker and a muscle barely in use looks the same whatever its role. A fascia lit through `surface` takes the highest intensity among the structures beneath it.

| Role | light (intensity 0) | full (intensity 1) |
|---|---|---|
| `drives` | 255, 252, 135 | 240, 100, 0 |
| `assists` | 255, 252, 135 | 250, 180, 80 |
| `holds` | 255, 252, 135 | 250, 245, 40 |
| `stretched` | 125, 180, 250 | 44, 114, 194 |

The app decides: other colours, one role at a time, or the stretch as a degree instead of a role. In the web viewer, `hmr.setRoles` takes structure ids by role, as a list (each at intensity 1) or with intensities, and `paintPalette` cells the same way (a set, or a map from cell to intensity):

```js
hmr.setRoles({ drives: { latissimus_dorsi_r: 1, biceps_brachii_long_r: 0.87 }, holds: ["erector_spinae_r"] });
```

**Example data.** Poses and clips the base has literature for carry `use`: the muscles they use, by role, each with its side and an intensity. It shows the feature with the example movements; your exercises bring their own, in the same form. The sources, the rule for the intensity and a confidence per entry are in `rig/usage.yaml` and [ADR 11](adr/11-roles-and-stretch.md); most intensities are derived from the role (drives 0.8, assists 0.5, holds 0.3), measured ones exist for the chin-up only.

`use` of the pose `plank`, shortened:

```json
"use": {"drives": {"rectus_abdominis_r": 0.45, "rectus_abdominis_l": 0.45, "external_oblique_r": 0.45},
        "assists": {"gluteus_maximus_r": 0.28, "gluteus_maximus_l": 0.28},
        "holds": {"erector_spinae_r": 0.17, "erector_spinae_l": 0.17}}
```

**Over a clip.** A muscle does not work equally hard all the time. A clip of a motion file may say so with `effort` beside its `use`: for each muscle a list of percentages at even steps from the clip's first frame to its last, whose highest is the muscle's intensity in `use`. The clips with `use` in `human-muscle-rig.motion.json` and the moves of `motion/` have it, ten steps a second. In between, the intensity lies on the line from step to step:

```js
const share = (time / clip.duration) * (steps.length - 1); // steps = effort.latissimus_dorsi_r, or .latissimus_dorsi for both sides
const [before, after] = [steps[Math.floor(share)], steps[Math.ceil(share)]];
const intensity = (before + (after - before) * (share % 1)) / 100;
```

Paint with it as the clip plays; some fifteen times a second are enough. The colours run from almost the grey of the muscles then, not from the light colour of the table, so that a muscle at rest looks at rest and lights up as it works (`roleColor` with `atWork` in `viewer/src/engine/roles.ts`). The numbers are estimated from the movement, not measured: [ADR 11](adr/11-roles-and-stretch.md) says how, and where they are weak.

### The stretch of a pose (checked against the pipeline)

Every muscle and tendon that spans a joint lists `attachments`: a path from where it attaches at one end to where it attaches at the other, through where it lies on the bones between. A point is `offset` metres from its `joint` in the rest pose and moves with it. On its way to a point the path passes the joints its `wraps` name, on the side `side` of each. The stretch is the length of the path in the pose over its length at rest; from `stretch.threshold` (1.045) on, the structure counts as stretched. Choose your own threshold if your exercises need it.

With R and t the world rotation and position of every joint, q its local rotation, and angle(x, y) = acos(x · y) for unit vectors:

```
point    = t[joint] + R[joint] * offset
segment  = |point - previous point|, plus for each of the point's wraps:
  c      = t[wrap.joint]
  side   = R[parent of wrap.joint] * slerp(identity, q[wrap.joint], 0.5) * wrap.side
  a, b   = distances of the previous point and the point from c; u, v the unit directions to them
  short  = angle(u, v)
  via    = angle(u, side) + angle(side, v)
  f      = (u + v) · side / |u + v|            (0 where u + v is 0)
  w      = clamp((0.1 - f) / 0.2, 0, 1)
  angle  = short + w * (via - short)
  radius = the smallest of wrap.radius, a and b
  touch  = acos(radius / a) + acos(radius / b)
  length = sqrt(a² + b² - 2ab cos(angle))                           if angle <= touch
           sqrt(a² - radius²) + sqrt(b² - radius²) + radius * (angle - touch)   otherwise
  add length minus |point - previous point|
length   = sum of the segments; the rest length is the same with every rotation the identity
```

The intensity of a stretch is how far it lies beyond the threshold: (ratio − `stretch.threshold`) / (`stretch.full` − `stretch.threshold`), at most 1, with `stretch.full` = 1.2 (20 % longer than at rest).

`wrap.side` is the direction halfway between the two points seen from the joint at rest, and turns with half the joint's rotation, as the tissue round it does. While it lies towards the short way between the two points (f at least 0.1), the path takes the short way: straight, or round the sphere where the straight line would cut it. Once it has turned behind (f at most −0.1), the path goes from one point via the side to the other, round the outside of the bend. In between the angle blends linearly, so the length changes continuously with the pose (short of a joint turned half round from rest, where its half rotation has two answers). `viewer/src/engine/stretch.ts` is the reference (`wrapped` holds the sphere); the viewer's tests hold it to the pipeline's values for every pose. The root translation does not matter. Paths are lines: a fan-shaped muscle is one line from the far end of its origin, and a long one stretches less as a whole than in its most stretched part (the erector spinae, sacrum to skull). A ratio compares a structure with itself; between two structures it says nothing about which stretch is felt more.

## The lighter model and patches

**The lighter model ends with 1.x.** The full model is not that large, and developing both is redundant work. Releases from 2.0.0 on leave its files and `variants.lite` out. Build new work on the full model; its patches stay.

A second model beside the full one, for devices that draw the full one slowly: the outer surface of the body as one closed surface in one part (a fraction of the full model's triangles, one draw call), each face carrying the cell of the structure beneath it, so highlighting works as before. Skeleton, joints, rest pose, clips, poses, groups, setups, palette layout and cells are the full model's, so skinning, posing, holds, roles and the stretch run unchanged on either. A spot that a pose opens shows the structure in front of it, never a plain core colour or a hole.

**Files and metadata.** `human-muscle-rig.lite.glb`, `.lite.meshopt.glb` and `.lite.usdz` sit beside the full files and embed the same clips; `.lite.noclips.usdz` holds the same model without them. The clip files (skeleton only, and the compact files), the palette image, the setup files and the notice serve both models. In `human-muscle-rig.json`, top-level `files` and `layers` stay the full model's; `variants.lite` describes the other:

```json
"variants": {"lite": {
  "files": {"glb": "human-muscle-rig.lite.glb", "glbMeshopt": "human-muscle-rig.lite.meshopt.glb", "usdz": "human-muscle-rig.lite.usdz",
            "usdzNoClips": "human-muscle-rig.lite.noclips.usdz"},
  "layers": [{"id": "body", "index": 0, "usdPrim": "/Figure/Rig/Body", "triangles": 40378}],
  "modes": ["normal"], "doubleSided": true}}
```

**The lighter USDZ without the timeline** (`variants.lite.files.usdzNoClips`) is the lighter USDZ less its animation: the same prims, mesh, skin weights, materials, palette image and rest pose, the skeleton's own rest transforms in place of frame 0 of the timeline, and nothing that depends on the examples, so it does not change when an example clip does and it is smaller by the size of the clips. An app that plays its own motion (the compact clip files, a motion file, keys of its own) loads it in place of the file with the timeline: `rig.availableAnimations` lists no joint animation, `jointTransforms` starts at the rest pose, and what the app sets on the joints draws as it does on the other file (the RealityKit check draws both in the same poses to the pixel). It is the lighter model only; the same loading as for `.lite.usdz` applies, including `faceCulling` none.

A structure may carry `variants`, the models on which it has surface of its own: `["full", "lite"]`, `["full"]` for deep muscles that never reach the lighter surface, `["lite"]` for the lighter model's hands and feet (smooth forms with separate fingers, layer `shell`, cells 485 to 488). Without it, a structure is on both. `triangles` stays the full model's count. What a structure shows through the surface of others is in `patches`; with neither surface nor patch on the model you loaded it shows nothing there. Default colours work as before: the `defaultColor` of the full model's layer whose `cells` range contains the cell. The lighter model's one layer has no cell range of its own.

**Modes and material.** Normal view only (`modes`): the surface is closed with nothing behind it, so alpha would cut holes into it, and there is no isolate and no x-ray. An app that wants focus paints the other cells lighter. The material is double-sided (glTF `doubleSided`, USD `doubleSided`), so a fold in a deep bend shows its own colour instead of a gap. An app that replaces the material keeps it double-sided: in three.js `side: THREE.DoubleSide`, and in RealityKit the new material's `faceCulling` is set to none. RealityKit loads the file's `doubleSided` as back-face culling, so every app sets `faceCulling` to none on the lighter model, whether it replaces the material or only recolours it; the RealityKit check (`rkcheck --lite`, check 12) fails if a configured material still culls.

**Patches.** A deep structure under others never shows in the normal view. A patch gives it a place: a cell of its own on the faces of a covering structure, where the deep one lies close beneath. `patches[]` lists `{cell, covering, deep, variants}` (ids with their side). Where the sartorius covers the iliacus and the psoas major:

```json
"patches": [{"cell": 336, "covering": "sartorius_r", "deep": ["iliacus_r", "psoas_major_r"], "variants": ["full", "lite"]}]
```

Where several deep structures lie beneath, a patch lists them all: cell 378 on the external oblique covers the iliopsoas and the internal oblique and transversus abdominis together. A patch is a whole region with a smooth outline ([ADR 19](adr/19-structure-colours-regions-islands-shared-cells.md)): on both models its faces are cut along it ([ADR 23](adr/23-app-views-closeups-and-outline-cuts.md)).

A patch cell lies in the cell range of its covering structure's layer, so an app that ignores `patches` paints it in that layer's default colour and the figure looks as before. Its highlights do not: a highlighted covering structure leaves its patch spots in the default colour. Apps that highlight adopt this rule when they paint the palette, on both models. In the normal view a patch cell takes the first that applies:

1. the highlight, if the covering structure's cell or the cell of any `deep` structure is highlighted;
2. the strongest role among the covering and the `deep` structures, in the order drives, assists, holds, stretched (the stronger role wins; see Roles), at the highest intensity of that role among them;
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

In RealityKit's cutout masks (Display modes) a patch cell is hidden and shown with its covering cell. A patch lists the `variants` it applies on; a cell that one model does not use is harmless there, because the palette is shared. `viewer/src/engine/palette.ts` and `tools/rkcheck/Sources/Palette.swift` implement the rule and are tested.

## The female body

A second figure with the same structures and her breasts' gland besides, for an app that shows a woman. She has a full set of files of her own, `human-muscle-rig.female.glb`, `human-muscle-rig.female.json` and so on, described by her own metadata, which says `"body": "female"` (the male figure's leaves `body` out). Every recipe of this document works on her unchanged: load her metadata and take the paths and numbers from it.

| The same on both bodies, by name or number | Each body's own: take it from its metadata |
|---|---|
| structure ids, names and groups, palette layout and cells, but `mammary_gland` and its group `breast`, hers alone | joint positions and the axes of some rotations |
| face indices in the full model's four underlying layers (`bones`, `muscles`, `connective`, `shell`) | face indices in `skin`, `fat` and the lighter model, the lighter model's structures (`structures[].variants`) and its `patches` |
| joint names and tree, `dof` names, `limits`, drivers | anchors' offsets, the balance's masses, the equipment's sizes and places |
| the names of the example poses and clips | their rotations, root translations and holds, and every baked frame |

**Motion belongs to a body.** A clip baked for one misses its bars, floor and balance on the other, as their arms, hips and equipment differ, and the two keys of the skeleton (`compatibility`, below) differ to say so. Bake your motion for each body you show and choose by the figure:

```sh
uv run python -m pipeline motion my-poses.json                 # the male body: build/motion/my-poses/
uv run python -m pipeline motion my-poses.json --body female   # the female body: build/female/motion/my-poses/
```

The file is written once, on the male body. For the female one the pipeline carries it first: the equipment at her size (a bar or ring as thick as it was), and the angles changed by a degree or two so that hands, feet and weight lie where they did. The `motion.json` it writes is the carried file, marked `"body": "female"`; `pipeline carry my-poses.json --body female` writes that alone, to be changed by hand and baked as it is. An app that places poses itself uses the motion file of the figure it shows, and does not place a file of one body on the other. Muscle roles (`use`) are by structure and hold for both.

Her chest's muscles are the pectoral as his are. Over them her skin and the chest's fat rise into breasts with the gland inside ([Skin and fat](#skin-and-fat)); the lighter model and the four layers beneath the cover have no breast. Her joints have the male figure's ranges.

## Android (not tested)

From the Filament documentation, not yet run: `gltfio` loads both GLB files (meshopt since 1.28.2), supports four influences and up to 255 joints, and lets you replace the palette with `MaterialInstance.setParameter("baseColorMap", texture, sampler)` using a `Texture` you create and update yourself. glTF `MASK` maps to a cutout material for isolate; x-ray needs a blended material with `setTransparencyMode(TWO_PASSES_ONE_SIDE)`.

## Attribution

Show the credit from `human-muscle-rig.NOTICE.md` (`files.notice`) where your app lists its licences. The same text is in `asset.extras.attribution` of the GLB and in the USD layer metadata.

## Versions

The release version follows SemVer on this contract. Major: a structure ID, joint name, the rest pose or the palette layout changed, or how the key of the skeleton is computed, or files were left out. Minor: structures, joints, clips, poses, equipment, files or metadata fields were added. Patch: mesh, weights or shading improved. Palette cells are never renumbered. Pin a version and check the files against `human-muscle-rig.SHA256SUMS`. 1.1.1 (2026-12-24) has other weights for the tensor fasciae latae and nothing else on the model. 1.1.0 (2026-12-22) adds the female body, in files of her own, the words that say how a prop looks (`finishes`; `finish`, `edge` and `bend` of a prop), and other meshes and muscle paths for six muscles of the trunk; the male figure's key of the skeleton is that of 1.0.0, so motion baked against it fits. 1.0.0 (2026-12-05) is the first release. Builds before it carried 0.1.0 and 0.2.0-alpha.1 and were not released; an app that took one finds in 1.0.0: one joint per finger bone in place of `fingers_01_r` and the rest (76 joints); patch cells that take faces from their covering structures, with the patch rule for apps that highlight (The lighter model and patches); and the files in one flat folder without meeting an app's own: `clips/<clip>.usdz` is `human-muscle-rig.clip.<clip>.usdz`, `setups/<setup>.glb` and `.usdz` are `human-muscle-rig.setup.<setup>.glb` and `.usdz`, `palette.png` is `human-muscle-rig.palette.png`, `NOTICE.md` is `human-muscle-rig.NOTICE.md` and `SHA256SUMS` is `human-muscle-rig.SHA256SUMS`; the metadata gives every path (`files`, `usdFile`, `setups.<setup>.files`), so an app that reads them from it needs no change. The lighter model, `variants`, `patches`, the hands and feet, the motion file (`files.motion`), each clip's compact `dataFile`, the key of the skeleton (`compatibility`), the lighter USDZ without the timeline (`variants.lite.files.usdzNoClips`) and the build record (`files.build`) are all part of 1.0.0.

### What an app built on 1.1.0 meets in the next release

- **Another skeleton, so another key.** 128 joints instead of 76. The 76 keep their names and places, but shoulder blade and collarbone hang on three new ones on either side, `girdle`, `shoulder` (which a pose may turn: a hang and a shrug draw it up) and `acromion`, and 46 more ride on bones to carry the muscles across the shoulder (Your own poses and clips: Shoulder rhythm, Riders). Motion baked on 1.1.0 has to be baked again; an app that turns named angles into rotations itself follows the two rules.
- **A face**, in files of its own (Face). The figure's files hold the same four layers as before, with the smooth head.
- **Skin with hair, and fat**, in files of their own (Skin and fat), and files with all of it (`complete`).
- **Other ranges** for the spine, neck, hip, thumb and the turn of the upper arm, and rules for what the joints leave each other (`jointRules`, `contact`): a pose inside the old ranges can lie outside of what a body can take (Limits of a pose).
- **A looser grip.** The point `palm` lies 10 mm further from the hand and the fingers of `bar_grip` close less, so that a hand with skin holds a bar; without skin the fingers stay 2 to 7 mm off it.

### The key of the skeleton

`compatibility.skeletonSha256` in `human-muscle-rig.json` tells an app whether motion baked against one build of the model fits another: the baked frames, the compact clip files and the muscle lists an app keeps depend on the joints and their rest positions, on the ids of the structures and on the anchors that place a body on equipment, and on nothing else. Two builds with the same key take the same baked motion; with another key it has to be checked or baked again.

The key is the SHA-256, as 64 lowercase hex digits, of the UTF-8 bytes of the canonical JSON of the array `[joints, structureIds, anchors]`, taken from the same file:

- `joints`: the metadata's `joints` in their order, each `[name, path, parent, position]` (`parent` is null for the root, `position` the three numbers as written);
- `structureIds`: the `id` of every entry of `structures`, sorted by their UTF-8 bytes;
- `anchors`: the top-level `anchors` value as it is, null when there is none.

Canonical JSON is what Python's `json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` writes: no whitespace; object keys sorted by UTF-8 bytes; in strings `\"`, `\\`, `\b \f \n \r \t` and `\u00xx` with lowercase hex for any other character below U+0020, everything else as it is; an integer as its digits, a float by Python's `repr` (the shortest digits that read back the same: `0.0`, `-0.0`, `8.4e-05`, `1e+22`); a number is an integer or a float as its text in the source says (`0` and `0.0` differ). The whole definition in Python (`pipeline/metadata.py`, `skeleton_key`):

```python
joints = [[j["name"], j["path"], j.get("parent"), j["position"]] for j in meta["joints"]]
ids = sorted(s["id"] for s in meta["structures"])
value = [joints, ids, meta.get("anchors")]
text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
key = hashlib.sha256(text.encode("utf-8")).hexdigest()
```

What moves the key: a joint's name, path, parent or position, the joints' order, a joint added or removed, a structure id added, removed or renamed, any change in the anchors. What does not: poses and clips (the examples), limits, degrees of freedom, masses, groups, names and texts, the palette, the lighter model's description, the file list, the version. An app that computes the key itself reads numbers as the file writes them and writes floats as Python does; `tests/test_metadata_contract.py` pins the key of a file with every kind of value (integers and floats, `-0.0`, exponents, escapes, non-ASCII text, a number past 64 bits) for a port to hold itself to.

### The build record

`human-muscle-rig.build.json` (`files.build`) says what an app copied when it took the release:

```json
{
 "name": "human-muscle-rig",
 "version": "1.1.1",
 "commit": "0123456789abcdef0123456789abcdef01234567",
 "modified": false,
 "builtAt": "2026-12-03T21:30:00Z",
 "metadataSha256": "…",
 "skeletonSha256": "…"
}
```

`commit` is the repository's HEAD when the files were built and `modified` whether `git status` showed changes then (untracked files count, ignored ones do not), so a release built from uncommitted work says so; both are null outside a git checkout. `builtAt` is UTC. `metadataSha256` is the hash of `human-muscle-rig.json` as shipped and `skeletonSha256` its `compatibility` key. The record is the one file of the release that differs between two builds of the same sources (its time), and no other file holds or reads it, so `human-muscle-rig.SHA256SUMS` lists it like the rest while every other line stays the same. Compare builds by the metadata's hash and the skeleton key, not by the record's own.
