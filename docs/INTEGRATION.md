# Using the model in an app

A guide for an app that shows the figure: load it, colour muscles, play a clip, set a pose. Each section says what most apps need and links the page with the rest; [the table at the end](#the-pages) lists them all.

Everything an app needs is in the files of a [release](https://github.com/robin38n/human-muscle-rig/releases). `human-muscle-rig.json`, the metadata, is the contract ([schema](../schema/metadata.schema.json)): take names, numbers and paths from it (`files`, `clips[].usdFile`, `clips[].dataFile`, `setups.<setup>.files`), never build them.

Metres, +Y up, +Z is the figure's front, +X its left. The rest pose is the anatomical position, upright with the palms forward. **Verified** samples run in this repository's checks (three.js in Node and Chromium, RealityKit on macOS); testing on a phone or tablet is the app's.

## The files

A release has two archives for each body: `human-muscle-rig-male-<version>.zip` with the figure and its smooth head, and `human-muscle-rig-male-head-muscles-<version>.zip` with the figure that has the muscles of its head, `complete` below, and its face. The female ones have `female` in their names. The figure is attached by itself too, as `human-muscle-rig.male.glb` and `.usdz` (in the archive `human-muscle-rig.glb`, without the body). The lighter model lies beside the figure alone; clips, equipment and metadata are in both.

One flat folder, every name beginning with `human-muscle-rig` (`…` below). Take one format of each: the compressed GLB for web and Android (needs `EXT_meshopt_compression` and `KHR_mesh_quantization`), the plain GLB for a loader without the first (a figure with [shapes](integration/shapes.md) needs the second there too), the USDZ for RealityKit and AR Quick Look.

| File | What it holds | `.glb` | `.meshopt.glb` | `.usdz` | Triangles |
|---|---|---|---|---|---|
| `human-muscle-rig` | the figure: muscles, bones, tendons and fasciae, a smooth head | 8.7 MB | 2.0 MB | 8.6 MB | 212,562 |
| `….face` | muscles of face and jaw, eyes, teeth, ears; lies beside the figure | 1.6 MB | 0.3 MB | 0.9 MB | 47,726 |
| `….complete` | the figure with its face, in one file | 10.3 MB | 2.2 MB | 9.7 MB | 256,672 |
| `….lite` | the lighter model, which ends with 1.x; also `.lite.noclips.usdz` (1.5 MB) | 2.4 MB | 0.8 MB | 4.3 MB | 39,374 |

Beside the models:

| File | Take it for |
|---|---|
| `human-muscle-rig.json` | every app: structures, joints, clips, poses, equipment, palette |
| `….NOTICE.md` | every app: the credit you must show |
| `….clip.<clip>.usdz` | one example clip in RealityKit |
| `….clip.<clip>.json.deflate` | the same clip as data, for an app that sets each frame itself; about 10 kB per second |
| `….setup.<setup>.glb`, `.usdz` | the equipment of a clip or pose |
| `….motion.json` | the example poses and clips as named angles, to copy and change |
| `….ports.json` | testing a port of the pose rules; not for the app |
| `….palette.png` | the default palette, for reference |
| `….build.json`, `….SHA256SUMS` | knowing and checking what you copied |

Most apps take the figure in one format, the metadata and the notice. The female body has the same set in a folder of her own.

## Highlight a muscle

Each structure (a muscle, a bone, a tendon) has an `id` and a `cell` in one palette texture that the whole figure samples. To colour it, repaint its cell; the mesh stays untouched. A cell is `cellPixels` wide and `rows` high, darkest at the top:

```
factor(row) = shadeMin + (1 - shadeMin) * row / (rows - 1)
pixel(row, cell) = cellColor * factor(row)
```

Sample with **linear filtering and no mipmaps**.

### three.js (verified)

```js
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const { scene, animations } = await loader.loadAsync(folder + meta.files.glbMeshopt);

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

const layerColor = new Map(meta.layers.map((l) => [l.id, l.defaultColor]));
const colorOf = new Map(meta.structures.map((s) => [s.id, s.defaultColor ?? layerColor.get(s.layer)]));
for (const s of meta.structures) paint(s.cell, colorOf.get(s.id));
for (const p of meta.patches) paint(p.cell, colorOf.get(p.covering));

scene.traverse((o) => {
  if (!o.isSkinnedMesh) return;
  o.frustumCulled = false;
  o.material.map = palette;
});

const lat = meta.structures.find((s) => s.id === "latissimus_dorsi_r");
paint(lat.cell, [214, 48, 38]);
```

### RealityKit (verified on macOS 27; iOS 18+ APIs)

```swift
let root = try await Entity(contentsOf: usdzURL)
let rig = root.findEntity(named: "Rig") as! ModelEntity      // one ModelEntity, one material per entry of layers[]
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

`paletteImage` is painted by the same formula ([an example](../tools/rkcheck/Sources/Palette.swift)). When a highlight changes, make it again and assign a new texture; it is 64 kB.

### Android (not tested)

From the Filament documentation, not yet run: `gltfio` loads both GLB files (meshopt since 1.28.2), supports four influences and up to 255 joints, and lets you replace the palette with `MaterialInstance.setParameter("baseColorMap", texture, sampler)` using a `Texture` you create and update yourself. glTF `MASK` maps to a cutout material for isolate; x-ray needs a blended material with `setTransparencyMode(TWO_PASSES_ONE_SIDE)`.

### Structures and groups

`groups[]` collects structures under training terms (`abs`, `lats`); highlight a group by painting every cell of its list. A structure that lies under a fascia names it in `surface`: in the normal view paint those cells too, or nothing shows. The same goes for deep muscles and their [patches](#patches).

More: [Highlighting, camera and display modes](integration/display.md). A complete three.js app is the [viewer](../viewer).

## Camera

Keep the height of the view at the point the camera orbits between 0.9 m (half the figure) and 2.4 m (all of it, arms overhead), from any side, from 15° below to 60° above: the figure is reviewed over that range only. The distance is `height / (2 * tan(fov / 2))`; keep the camera outside the posed figure and above the floor. More: [Camera](integration/display.md#camera).

## Display modes

Beside the normal view, the figure can show chosen structures alone on the bones (isolate) or solid inside a translucent body (x-ray). Both need materials of their own, in RealityKit a mask texture and for x-ray a second instance: [Display modes](integration/display.md#display-modes).

## Animation

Every clip in `clips[]` keys every joint, so playing one never depends on what ran before.

In three.js the clips are in the GLB by name: `new THREE.AnimationMixer(scene).clipAction(animations.find((c) => c.name === "crunch")).play()`. In RealityKit play a clip's own file on the figure (verified):

```swift
let carrier = try await Entity(contentsOf: clipURL)            // human-muscle-rig.clip.crunch.usdz
let source = carrier.findEntity(named: "Rig")!
let clip = source.availableAnimations.first { $0.definition is SampledAnimation<JointTransforms> }!
rig.playAnimation(clip.repeat(), transitionDuration: 0.3)
```

Play it on `Rig`, not on the file's root. More: [Playing clips](integration/animation.md).

### Compact clip files

An app that scrubs a clip or changes its speed takes it as data (`dataFile`) and sets each frame itself: [the Swift that reads it](integration/animation.md#compact-clip-files).

## Your own poses and clips

`poses` in the metadata holds ready poses: a rotation for every joint that leaves the rest pose, and a `rootTranslation` that puts the figure on the floor or its equipment (verified). For a natural stance show `stand`: arms hanging, palms to the body.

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

For poses of your own, write angles by name or set them in the viewer, and let the pipeline bake and check them: `uv run python -m pipeline motion my-poses.json` ([Bake and check](integration/baking-and-checks.md)). The result plays like the examples. An app that turns angles into rotations itself needs six more rules, for the shoulder and the joints in between: [Poses and clips](integration/poses.md).

Where arms and legs bend, a few shapes beside the skin weights keep the muscles in form. The clips key them; for a pose of your own work out how much it takes of each, from the rotations of a few joints: [Shapes of the limbs](integration/shapes.md).

### The other side

A one-sided pose or clip is mirrored by the app as it shows it: [a few lines](integration/poses.md#the-other-side).

### Motion files

Poses as named angles and clips as timed keys are written in a motion file (JSON); `human-muscle-rig.motion.json` has the examples: [Motion files](integration/motion-files.md).

## Limits of a pose

The rig stops nothing. If users pose the figure, clamp each angle to `limits` of its joint and ask the rules on what joints leave each other (`jointRules`, `contact`): [Limits of a pose](integration/limits.md).

## Equipment

A clip or pose that needs a bar, a wall or rings names a `setup`. Load the file of that setup and add it beside the figure with no transform; the root translation already puts the figure on it. Show it with that clip and hide the others. More:

- [Equipment and holds](integration/equipment.md): places on the body, and rings and bands, which an app moves each frame
- [How a prop looks](integration/prop-looks.md): materials and shapes, to draw a prop yourself
- [Keeping a figure on its holds](integration/placing.md): the solver, for posing at runtime

## Roles

How hard each muscle works can be worked out for any pose or movement from `masses`, `muscles` and `work`, and what a pose stretches from `attachments`. Or the app gives the muscles itself, in the colours of their roles: `drives`, `assists`, `holds` or `stretched`, the darker the harder. [Roles and stretch](integration/roles-and-stretch.md) has both.

## Face

The figure has a smooth head. For a face load its file beside the figure, give it the same joint transforms every frame and the same palette, and leave out the structures that `face.replaces` names: [Face](integration/face.md).

## Patches

A patch is a cell on a covering muscle that shows a deep one beneath it. An app that highlights paints it with the highlight of the deep one, else as the covering structure. The rule in code, deep muscles at work shown through glass, and the lighter model: [Patches and the lighter model](integration/lighter-model-and-patches.md).

## The female body

She has the same structures, joints and clips in files of her own, `human-muscle-rig.female.…`, with her own metadata; every recipe here works on her unchanged. Motion baked for one body does not fit the other: [The female body](integration/female-body.md).

## Testing a port

For the pose rules in another language, `human-muscle-rig.ports.json` gives inputs and the result of each step: [Testing a port](integration/testing-a-port.md).

## Attribution

Show the credit from `human-muscle-rig.NOTICE.md` (`files.notice`) where your app lists its licences. The same text is in `asset.extras.attribution` of the GLB and in the USD layer metadata. An app that ships the metadata ships the notice with it, which also credits the models that the forces in `muscles` come from.

## Versions

Releases follow SemVer on the metadata: a major version may rename structures or joints, a minor one adds, a patch improves the mesh. Pin a version. Motion you baked fits another build when `compatibility.skeletonSha256` is the same: [Versions](integration/versions.md), with what changes for an app built on 1.1.

### The build record

`human-muscle-rig.build.json` says which commit a release was built from: [The build record](integration/versions.md#the-build-record).

## The pages

| Page | What is in it | Who needs it |
|---|---|---|
| [Highlighting, camera and display modes](integration/display.md) | structures, palette layout, camera range, isolate and x-ray | an app with more than plain highlights |
| [Face](integration/face.md) | loading it, what to leave out | an app that shows the muscles of the face |
| [Playing clips](integration/animation.md) | keys in the files, one timeline, compact clip files | an app that scrubs clips or plays many |
| [Poses and clips](integration/poses.md) | angles to rotations, the six rules, mirroring | an app that poses at runtime |
| [Shapes of the limbs](integration/shapes.md) | what keeps the muscles of a bent limb in form | an app that poses at runtime |
| [Motion files](integration/motion-files.md) | the format, its Swift types | authors of poses; an app that reads them |
| [Bake and check](integration/baking-and-checks.md) | the command, its output, contact, stance and balance | authors of poses |
| [Limits of a pose](integration/limits.md) | rules between joints, contact | an app whose users pose the figure |
| [Equipment and holds](integration/equipment.md) | setups, anchors, holds, rings, bands | an app that shows equipment |
| [How a prop looks](integration/prop-looks.md) | materials, edges, the grain of foam | an app that draws props itself |
| [Keeping a figure on its holds](integration/placing.md) | the solver, step by step | a port of the pose rules |
| [Testing a port](integration/testing-a-port.md) | reference data and its Swift types | a port of the pose rules |
| [Roles and stretch](integration/roles-and-stretch.md) | colours, intensity, the work and the stretch of a pose | an app that shows how muscles work |
| [Patches and the lighter model](integration/lighter-model-and-patches.md) | the rule for patch cells, the lighter files | an app that highlights deep muscles |
| [The female body](integration/female-body.md) | what the bodies share, carrying motion | an app that shows a woman |
| [Versions](integration/versions.md) | SemVer, key of the skeleton, build record, what changes | an app that takes a new release |
