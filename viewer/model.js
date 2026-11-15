import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

const SOFT_LAYERS = new Set(["muscles", "connective", "shell"]);
const _v = new THREE.Vector3();

// Load the GLB and give every layer its own materials, all sharing the palette texture.
export async function loadModel(url, meta, palette, veilPalette) {
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(url);
  const skinned = [];
  gltf.scene.traverse((o) => o.isSkinnedMesh && skinned.push(o));
  const byIndex = [...meta.layers].sort((a, b) => a.index - b.index);
  if (skinned.length !== byIndex.length) {
    throw new Error(`GLB has ${skinned.length} skinned meshes, metadata lists ${byIndex.length} layers`);
  }

  const layers = {};
  skinned.forEach((mesh, i) => {
    const id = byIndex[i].id;
    mesh.frustumCulled = false;
    mesh.name = id;
    const materials = makeMaterials(palette, veilPalette);
    layers[id] = {
      id, mesh, visible: true, veiled: false, ...materials,
      prepassMesh: twin(mesh, materials.depthOnly), veilMesh: twin(mesh, materials.veil),
    };
  });

  const bones = [];
  gltf.scene.traverse((o) => o.isBone && bones.push(o));
  const rest = bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() }));
  const boneByName = new Map(bones.map((b) => [b.name, b]));
  const root = boneByName.get(meta.joints.find((j) => j.parent === null).name);

  const mixer = new THREE.AnimationMixer(gltf.scene);
  const clips = new Map(gltf.animations.map((c) => [c.name, c]));
  return { scene: gltf.scene, layers, bones, rest, boneByName, root, mixer, clips };
}

// `map` carries the mode in its alpha (0 = not drawn by the cutout material); `veilMap` is opaque throughout.
function makeMaterials(map, veilMap) {
  const opaque = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0 });
  const cutout = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0, alphaTest: 0.5 });
  // Translucent pass: drawn after a colour-less depth pre-pass so a layer never blends with itself.
  const veil = new THREE.MeshStandardMaterial({
    map: veilMap, roughness: 0.75, metalness: 0,
    transparent: true, opacity: 0.22, depthWrite: false, depthFunc: THREE.LessEqualDepth,
  });
  const depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, transparent: true });
  return { opaque, cutout, veil, depthOnly };
}

// Same geometry and skeleton as `mesh`, drawn with another material.
function twin(mesh, material) {
  const copy = new THREE.SkinnedMesh(mesh.geometry, material);
  copy.position.copy(mesh.position);
  copy.quaternion.copy(mesh.quaternion);
  copy.scale.copy(mesh.scale);
  copy.frustumCulled = false;
  copy.visible = false;
  mesh.parent.add(copy);
  copy.bind(mesh.skeleton, mesh.bindMatrix);
  return copy;
}

export function setLayerVisibility(model, flags) {
  for (const [id, on] of Object.entries(flags)) {
    if (model.layers[id]) model.layers[id].visible = !!on;
  }
  applyVisibility(model);
}

function applyVisibility(model) {
  for (const l of Object.values(model.layers)) {
    l.mesh.visible = l.visible;
    l.prepassMesh.visible = l.veilMesh.visible = l.visible && l.veiled;
  }
}

// normal: everything opaque. isolate: soft layers draw only the cells the palette leaves opaque.
// xray: the same, plus every soft layer once more as a translucent veil (depth pre-pass, then blended).
export function setMode(model, mode, opacity) {
  let slot = 10;
  for (const l of Object.values(model.layers)) {
    const soft = SOFT_LAYERS.has(l.id);
    l.veil.opacity = opacity;
    l.mesh.material = !soft || mode === "normal" ? l.opaque : l.cutout;
    l.veiled = soft && mode === "xray";
    if (l.veiled) {
      l.prepassMesh.renderOrder = slot++;
      l.veilMesh.renderOrder = slot++;
    }
  }
  applyVisibility(model);
}

// Pose from a clip at a time (seconds), a static pose from the metadata (`poses[name]`: rotations by joint
// name and a root translation), or the rest pose when both are null.
export function setPose(model, clip, time, joints = null) {
  model.mixer.stopAllAction();
  model.bones.forEach((b, i) => {
    b.position.copy(model.rest[i].p);
    b.quaternion.copy(model.rest[i].q);
    b.scale.copy(model.rest[i].s);
  });
  if (clip) {
    const clipData = model.clips.get(clip);
    if (!clipData) throw new Error(`unknown clip ${clip}`);
    model.mixer.clipAction(clipData).play();
    model.mixer.setTime(time);
  } else if (joints) {
    for (const [name, q] of Object.entries(joints.rotations)) model.boneByName.get(name).quaternion.fromArray(q);
    model.root.position.add(_v.fromArray(joints.rootTranslation));
  }
  model.scene.updateMatrixWorld(true);
  for (const l of Object.values(model.layers)) l.mesh.skeleton.update();
}

// World positions of the given vertices of a layer after skinning; all vertices when `indices` is omitted.
export function skinnedPositions(model, layer, indices) {
  const mesh = model.layers[layer].mesh;
  indices ??= Array.from({ length: mesh.geometry.attributes.position.count }, (_, i) => i);
  return indices.map((i) => {
    mesh.getVertexPosition(i, _v);
    mesh.localToWorld(_v);
    return [_v.x, _v.y, _v.z];
  });
}
