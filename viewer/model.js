import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

const SOFT_LAYERS = new Set(["muscles", "connective", "shell"]);

// Load the GLB and give every layer its own materials, all sharing the palette texture.
export async function loadModel(url, meta, palette) {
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
    layers[id] = { id, mesh, visible: true, ...makeMaterials(palette), prepassMesh: makePrepassMesh(mesh) };
  });

  const bones = [];
  gltf.scene.traverse((o) => o.isBone && bones.push(o));
  const rest = bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() }));

  const mixer = new THREE.AnimationMixer(gltf.scene);
  const clips = new Map(gltf.animations.map((c) => [c.name, c]));
  return { scene: gltf.scene, layers, bones, rest, mixer, clips };
}

function makeMaterials(map) {
  const opaque = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0 });
  // Translucent pass: drawn after a colour-less depth pre-pass so a layer never blends with itself.
  const ghost = new THREE.MeshStandardMaterial({
    map, roughness: 0.75, metalness: 0,
    transparent: true, opacity: 0.22, depthWrite: false, depthFunc: THREE.LessEqualDepth,
  });
  const cutout = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0, alphaTest: 0.5 });
  const depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, transparent: true });
  return { opaque, ghost, cutout, depthOnly };
}

// Same geometry and skeleton as `mesh`, drawn only into the depth buffer.
function makePrepassMesh(mesh) {
  const pre = new THREE.SkinnedMesh(mesh.geometry, undefined);
  pre.position.copy(mesh.position);
  pre.quaternion.copy(mesh.quaternion);
  pre.scale.copy(mesh.scale);
  pre.frustumCulled = false;
  pre.visible = false;
  mesh.parent.add(pre);
  pre.bind(mesh.skeleton, mesh.bindMatrix);
  return pre;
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
    l.prepassMesh.visible = l.visible && l.mesh.material === l.ghost;
  }
}

// Render order: bones, then per translucent layer a depth pre-pass followed by its blended pass.
export function setMode(model, mode, opacity) {
  let slot = 10;
  for (const l of Object.values(model.layers)) {
    const soft = SOFT_LAYERS.has(l.id);
    l.ghost.opacity = opacity;
    l.mesh.material = !soft || mode === "normal" ? l.opaque : mode === "xray" ? l.ghost : l.cutout;
    l.mesh.renderOrder = 0;
    if (soft && mode === "xray") {
      l.prepassMesh.material = l.depthOnly;
      l.prepassMesh.renderOrder = slot++;
      l.mesh.renderOrder = slot++;
    }
  }
  applyVisibility(model);
}

// Pose from a clip at a time (seconds), or the rest pose when clip is null.
export function setPose(model, clip, time) {
  model.mixer.stopAllAction();
  if (clip) {
    const clipData = model.clips.get(clip);
    if (!clipData) throw new Error(`unknown clip ${clip}`);
    model.mixer.clipAction(clipData).play();
    model.mixer.setTime(time);
  } else {
    model.bones.forEach((b, i) => {
      b.position.copy(model.rest[i].p);
      b.quaternion.copy(model.rest[i].q);
      b.scale.copy(model.rest[i].s);
    });
  }
  model.scene.updateMatrixWorld(true);
  for (const l of Object.values(model.layers)) l.mesh.skeleton.update();
}

const _v = new THREE.Vector3();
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
