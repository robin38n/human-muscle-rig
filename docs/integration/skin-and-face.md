# Skin, fat, hair and face

For an app that shows more than muscles and bones: how to lay the cover (skin, fat, hair) and the face over the figure, what to leave out beneath them, and the cells that change the colour of skin, hair and eyes.

## Load the cover

The full model's skin and the subcutaneous fat beneath it come in files of their own, `cover.files`, on the same skeleton, with four parts in the order of `cover.layers[].index`: `fat`, `skin`, `hair`, and `head_skin` for the smooth head ([Face](#face)). To show them, load the file beside the full model and give it the same joint transforms every frame, the same palette texture and the same material settings.

Draw skin and fat from outside alone, as the files have them: drawn from both sides they show rows of dots along the outlines. The hair alone is drawn from both (`doubleSided` of its layer).

- **three.js:** bind its `SkinnedMesh`es to the full model's bones, `mesh.bind(new THREE.Skeleton(bonesOfTheFullModelByName, mesh.skeleton.boneInverses), mesh.bindMatrix)`: a compressed file keeps its scale in its own inverse bind matrices, so two files do not share a `Skeleton` (`addBeside` in [`viewer/src/engine/model.ts`](../../viewer/src/engine/model.ts)). `visible` switches each, the hair with the skin (`with` of its layer).
- **RealityKit:** its `Rig` is a `ModelEntity` of its own with a material for each part; set `jointTransforms` on both entities. Hide a part by its material, as [the x-ray recipe](display.md#display-modes) hides the veil's bones: `blending = .transparent(opacity: .init(scale: 0))`, `opacityThreshold = 0.5`. A material of your own for the hair needs `faceCulling = .none`. RealityKit works out the normals of a mesh on joints from its posed surface, not from the file's. Not run on a device yet.

The figure is placed by the full model's own layers: leave the cover out wherever you look for its lowest point or what touches the floor or a prop. Where it rests on fat (lying on the back, sitting) the skin can lie a few millimetres in the floor.

## Leave out what the cover hides

Both layers fit over the underlying meshes at rest. In motion, skinning alone can still let surfaces cross, especially under a raised arm. Follow these rules in the solid view.

- **With the skin shown,** draw no other layer: at rest it hides all of them.
- **With fat shown,** leave out every structure with `coveredBy` whose listed fat structures are all shown (the patch cells on it as well, `patches[].covering`): at rest the fat hides it. Structures without `coveredBy` stay drawn: the fat leaves some of each bare (nose, ears, eyes, fingers and toes).

In x-ray nothing is left out, as the cover is veiled. How to leave a structure out of a mesh: [Face](#face).

## Morphs

Joints alone leave the skin of a raised arm in creases, so skin and fat have morph targets as well (those of the hair move nothing): `cover.morphs`, thirteen for each shoulder, in the order of the glTF mesh's targets, in the USDZ blend shapes by `name`. The clips of the complete files carry their weights, no other clip does: set them in every frame from the pose you show. Each is one entry of the rotation of `joint` as `against` sees it, with both rotations in the figure's space: column `row` of the matrix of `against` times column `column` of that of `joint`, less 1 where `row` and `column` are the same. So all are 0 at rest, and some go below 0. In three.js `takeMorphs` in `model.ts` does it, in RealityKit:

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

## Skin and hair

The skin is one closed surface in nine structures, each with a cell of its own: `skin` (the body's), `skin_head` (from under the jaw up), `scalp`, `lips`, `eyebrows`, `nails`, and the front of the eyes, `eye_front`, `iris_front` and `pupil_front`, over which the skin runs on just in front of the eyeballs. Give `skin` and `skin_head` the same paint. The part `hair` holds `hair` and `eyelashes`, with the single hairs of the brows in the cell of `eyebrows`; without it the hair looks cropped.

**Another person** is a few cells: skin in `skin` and `skin_head`, with `lips` a little darker and redder; hair in `hair`, `scalp`, `eyebrows` and `eyelashes`; eyes in `iris_front`.
Keep each one's `shadeMin` and `fades` and repaint what fades into the skin with it, and no border shows ([The palette](display.md#the-palette)). For a bald head leave the part `hair` out and fill every row of `scalp` with the skin's colour.

## Fat

The fat beneath the skin has eleven structures: `subcutaneous_fat_chest`, `_abdomen` (with the flanks), `_back`, `_buttocks` (with the hips), `_upper_arm`, `_thigh`, `_thin` (forearms and lower legs), `_neck`, `_head`, `_hand` and `_foot`. Lids, lips, ears, nose and nails have none beneath them. Hide `_thin`, `_neck`, `_head`, `_hand` and `_foot` to show the main depots over the muscles. All take paint like any other structure and belong to the soft layers' veil in x-ray. The lighter model has neither layer. How thick it is and why: [ADR 44](../adr/44-skin-and-fat.md).

On the female body the fat of the breasts belongs to `subcutaneous_fat_chest`, and the mammary gland inside is a structure of the fat layer of its own, `mammary_gland` (cell 503), which the male body does not have. The gland has `coveredBy: ["subcutaneous_fat_chest"]`: hide that depot, or highlight the gland in x-ray, to show it.

## Face

The figure has a smooth head, the structure `head`. What makes a face lies in files of its own, `face.files`: the muscles of face and jaw, eyes, teeth, tongue, ears and the cartilages of the nose. Its four parts, in the order of `face.layers[].index`, each go `with` a layer of the figure and share its colour, cells and view modes. To show the face, load the file beside the figure as you load [the cover](#load-the-cover), show each part with its layer, and leave out the structures that `face.replaces` names, which is the smooth head.

The skin has a shape for either head. The face's is in the parts `skin` and `hair`. With the smooth head show the part `head_skin` along with the skin, and leave out the structures it `replaces`: the skin, the hair and the fat of the head. It runs on into the skin of the neck, and its cell is that of `skin`, so it takes the skin's paint by itself. Leave it out with the face.

- **three.js:** leave structures out by dropping their triangles from the index (`leaveOut` in [`viewer/src/engine/model.ts`](../../viewer/src/engine/model.ts)); then no view mode has to know of it.
- **RealityKit:** leave structures out with an opacity mask that is black in their cells and an `opacityThreshold` of 0.5, as isolate does ([Display modes](display.md#display-modes)). The smooth head is all of the figure's part `shell`: hiding that by its material does as well. Not run on a device or by the checks.
