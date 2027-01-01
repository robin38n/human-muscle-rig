# Shapes of the limbs

**The files have no shapes yet** ([state](../muscle-mechanics.md#state)). The exporter, the metadata and the viewer know them already; this page says in what form they come.

For an app that poses the figure itself: where arms and legs bend, skin weights alone let a muscle lose its volume and pass through its neighbour. A few shapes beside them move the muscle's points in the rest pose, before the skinning, so that it comes out as the pipeline worked it out ([ADR 71](../adr/71-muscles-from-solved-volumes.md)).

**A clip from the files needs nothing:** it keys the shapes in step with the joints, as morph target weights in the GLB and as blend shape weights in the USDZ. An app that leaves them out shows the figure as the weights alone pose it.

## Where they are

What of a layer has shapes is a part of its own beside the figure's mesh, one for each limb and side: `arm_r_muscles`, `leg_l_connective` and so on, each an entry of `layers[]` `with` the layer it is shown with, whose colour, cells and view modes it shares. Its `shapes` are the names of its morph targets, in their order. A structure in such a part names it as its `part`.

Both GLBs with shapes need `KHR_mesh_quantization`. The compressed one also needs `EXT_meshopt_compression`. A reader of the plain file must read sparse accessors and the stride of each vertex attribute. Moves and turns are signed normalized shorts. The two can share the same list of point numbers. Normals at rest are signed normalized bytes or shorts, skin weights unsigned normalized shorts or floats.

The two sides can share the points and moves of a limb. Add the moves and turns in the mesh's own units before skinning. Use the inverse bind matrices of **that mesh's skin**. They take its points to metres and can reflect them across the middle of the body. In USD use `primvars:skel:geomBindTransform`. The triangles and joints are already those of the right side or the left. Normalize the resulting normals.

## How much of each a pose takes

`shapes[]` at the top of the metadata has an entry for each region and side: `names` of its shapes, the `joints` that drive it, and the numbers of a smooth function of those joints' local rotations alone. It is 0 in the rest pose. For each shape k

    c[k] = offset[k] + sum over the poses r of factors[r][k] * d[r]
    d[r] = sum over m of sqrt(width[m]² + sum over the joints j of scale[m][j] * (1 - dot(q[j], poses[r][j])²))

with `q[j]` the joint's local rotation as a unit quaternion x, y, z, w. `d` says how far the pose is from pose r, measured by each joint alone and, where there are two, by both. `q` and `-q` give the same. The left side has an entry of its own. Work in double precision until the sum is complete. A shape may take less than 0 or more than 1. Do not clamp it.

Use the result directly in USD. In a GLB multiply it by the mesh's `extras.shapeScale` (1 if absent, `userData.shapeScale` in three.js). Only do this for a pose you set yourself. The weights keyed in a clip already include it.

```js
function shares(shape, rotationOf) {                              // rotationOf(name) → [x, y, z, w]
  const q = shape.joints.map(rotationOf);
  const out = [...shape.offset];
  shape.poses.forEach((pose, r) => {
    const turned = pose.map((p, j) => 1 - p.reduce((sum, v, i) => sum + v * q[j][i], 0) ** 2);
    let d = 0;
    shape.scale.forEach((scale, m) => {
      const far = turned.reduce((sum, t, j) => sum + scale[j] * t, shape.width[m] ** 2);
      d += Math.sqrt(Math.max(far, 0));
    });
    out.forEach((_, k) => (out[k] += shape.factors[r][k] * d));
  });
  return out;
}

// three.js: after the bones are set, before the frame is drawn
const taken = new Map();
for (const shape of meta.shapes) {
  shares(shape, (name) => bones.get(name).quaternion.toArray()).forEach((c, k) => taken.set(shape.names[k], c));
}
scene.traverse((o) => {
  if (!o.morphTargetDictionary) return;
  const scale = o.userData.shapeScale ?? 1;
  for (const [name, k] of Object.entries(o.morphTargetDictionary)) o.morphTargetInfluences[k] = (taken.get(name) ?? 0) * scale;
});
```

three.js keeps every target for every vertex of a part, some 32 bytes each; with the limbs apart that is a few megabytes. The [viewer](../../viewer/src/engine/forms.ts) adds the shapes to the vertices itself instead and gives the graphics card none.

**RealityKit (iOS 18, not checked: no Mac took part).** The USDZ holds them as `BlendShape` prims under each limb's mesh. A limb should come as a part of the same `ModelEntity` with a material of its own, after those of the layers: give each the texture and the mask of its `with`. The mapping is made once from the mesh, the weights set each frame:

```swift
let mapping = BlendShapeWeightsMapping(meshResource: rig.model!.mesh)
rig.components.set(BlendShapeWeightsComponent(weightsMapping: mapping))

// after rig.jointTransforms is set
var weights = rig.components[BlendShapeWeightsComponent.self]!
for i in weights.weightSet.indices {
    let names = weights.weightSet[i].weightNames
    weights.weightSet[i].weights = BlendShapeWeights(names.map { taken[$0] ?? 0 })
}
rig.components.set(weights)
```

Developers report that weights set this way stop showing while `playAnimation` runs: an app that mixes both should look at that first, or set joints and weights itself ([Compact clip files](animation.md#compact-clip-files)).

## What is worked out without them

The floor rule and the solver that keeps a figure on its holds take the surface without shapes, in the pipeline, in `human-muscle-rig.ports.json` and in the viewer: hands, feet and seat have none, and lying on a limb is off by a millimetre or two. The lighter model has the weights and not the shapes.
