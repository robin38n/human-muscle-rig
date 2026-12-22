import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import type { Head, Meta, Mode, Pose, PropSpec, Quat, Variant, Vec3 } from "./meta";
import { STRAP } from "./rings";

const SOFT_LAYERS = new Set(["muscles", "connective", "shell", "fat", "skin", "head", "head_skin"]);
const _v = new THREE.Vector3();

interface Materials {
  opaque: THREE.MeshStandardMaterial;
  cutout: THREE.MeshStandardMaterial;
  veil: THREE.MeshStandardMaterial;
  depthOnly: THREE.MeshBasicMaterial;
}

export interface ModelLayer extends Materials {
  id: string;
  /** Over the other layers (metadata `cover`) or in their place (`plainHead`): left out of the figure's lowest point. */
  cover: boolean;
  mesh: THREE.SkinnedMesh;
  visible: boolean;
  veiled: boolean;
  prepassMesh: THREE.SkinnedMesh;
  veilMesh: THREE.SkinnedMesh;
}

export interface Model {
  scene: THREE.Group;
  layers: Record<string, ModelLayer>;
  bones: THREE.Bone[];
  rest: { p: THREE.Vector3; q: THREE.Quaternion; s: THREE.Vector3 }[];
  boneByName: Map<string, THREE.Bone>;
  root: THREE.Bone;
  mixer: THREE.AnimationMixer;
  clips: Map<string, THREE.AnimationClip>;
}

// Load the GLB of a variant and give every layer its own materials, all sharing the palette texture.
export async function loadModel(
  url: string,
  meta: Meta,
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
  variant: Variant = "full",
): Promise<Model> {
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(url);
  const skinned: THREE.SkinnedMesh[] = [];
  gltf.scene.traverse((o) => o instanceof THREE.SkinnedMesh && skinned.push(o));
  const lite = variant === "lite" ? meta.variants?.lite : undefined;
  if (variant === "lite" && !lite) throw new Error("the metadata describes no lighter model");
  const byIndex = [...(lite?.layers ?? meta.layers)].sort((a, b) => a.index - b.index);
  if (skinned.length !== byIndex.length) {
    throw new Error(`GLB has ${skinned.length} skinned meshes, metadata lists ${byIndex.length} layers`);
  }

  const layers: Record<string, ModelLayer> = {};
  const cover = new Set(meta.layers.filter((l) => l.cover).map((l) => l.id));
  skinned.forEach((mesh, i) => {
    const id = byIndex[i].id;
    mesh.frustumCulled = false;
    mesh.name = id;
    const materials = makeMaterials(palette, veilPalette, lite?.doubleSided);
    layers[id] = {
      id,
      cover: cover.has(id),
      mesh,
      visible: true,
      veiled: false,
      ...materials,
      prepassMesh: twin(mesh, materials.depthOnly),
      veilMesh: twin(mesh, materials.veil),
    };
  });

  const bones: THREE.Bone[] = [];
  gltf.scene.traverse((o) => o instanceof THREE.Bone && bones.push(o));
  const rest = bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() }));
  const boneByName = new Map(bones.map((b) => [b.name, b]));
  const root = boneByName.get(meta.joints.find((j) => j.parent === null)!.name)!;

  const mixer = new THREE.AnimationMixer(gltf.scene);
  const clips = new Map(gltf.animations.map((c) => [c.name, c]));
  return { scene: gltf.scene, layers, bones, rest, boneByName, root, mixer, clips };
}

/** The plain head (`Meta.plainHead`) as two more layers of the full model, on its bones and hidden until `setHead`. */
export async function addPlainHead(
  model: Model,
  base: string,
  meta: Meta,
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
) {
  const { files, layers } = meta.plainHead!;
  const gltf = await new GLTFLoader().loadAsync(base + files.glb);
  const parts: THREE.SkinnedMesh[] = [];
  gltf.scene.traverse((o) => o instanceof THREE.SkinnedMesh && parts.push(o));
  if (parts.length !== layers.length) throw new Error(`the plain head has ${parts.length} parts, not ${layers.length}`);
  const beside = Object.values(model.layers)[0].mesh.parent!;
  for (const { id, index } of layers) {
    const mesh = parts[index];
    const bones = mesh.skeleton.bones.map((b) => model.boneByName.get(b.name)!);
    const skeleton = new THREE.Skeleton(bones, mesh.skeleton.boneInverses); // the compressed model's have its scale in
    beside.add(mesh);
    mesh.bind(skeleton, mesh.bindMatrix);
    mesh.frustumCulled = false;
    mesh.name = id;
    const materials = makeMaterials(palette, veilPalette);
    model.layers[id] = {
      id,
      cover: true,
      mesh,
      visible: false,
      veiled: false,
      ...materials,
      prepassMesh: twin(mesh, materials.depthOnly),
      veilMesh: twin(mesh, materials.veil),
    };
  }
  applyVisibility(model);
}

/**
 * Draw the full model with its face or without: the faces of the structures the plain head stands for are left out of
 * its meshes, so that in no view mode anything of them is seen, veiled or picked.
 */
export function setHead(model: Model, meta: Meta, head: Head) {
  const gone = new Set(meta.plainHead?.replaces);
  const cells = new Set(meta.structures.filter((s) => gone.has(s.id)).map((s) => s.cell));
  for (const { id, mesh } of Object.values(model.layers)) {
    if (id === "head" || id === "head_skin") continue;
    const { geometry } = mesh;
    const kept = geometry.userData as Partial<Record<Head, THREE.BufferAttribute>>;
    if (!kept.face) {
      const whole = geometry.index!;
      const uv = geometry.attributes.uv;
      const index: number[] = [];
      for (let i = 0; i < whole.count; i += 3) {
        const cell = Math.floor(uv.getX(whole.getX(i)) * meta.palette.cells);
        if (!cells.has(cell)) index.push(whole.getX(i), whole.getX(i + 1), whole.getX(i + 2));
      }
      kept.face = whole;
      const Indices = whole.array.constructor as Uint32ArrayConstructor;
      kept.plain = index.length < whole.count ? new THREE.BufferAttribute(new Indices(index), 1) : whole;
    }
    geometry.setIndex(kept[head]!);
  }
}

/**
 * The props of every setup, loaded from their GLBs and hidden; `showSetup` picks the one on stage. A band's node is
 * empty in the files: its strand is added here, to be drawn between its ends each frame (engine/bands.ts).
 */
export async function loadSetups(base: string, meta: Meta): Promise<Map<string, THREE.Group>> {
  const loader = new GLTFLoader();
  const loaded = await Promise.all(
    Object.entries(meta.setups).map(async ([name, setup]) => {
      const { scene } = await loader.loadAsync(base + setup.files.glb);
      for (const prop of setup.props ?? []) if (prop.kind === "band") scene.getObjectByName(prop.id)?.add(strand(prop));
      scene.name = name;
      scene.visible = false;
      return [name, scene] as const;
    }),
  );
  return new Map(loaded);
}

/** A band's strand, hidden until placed: a cylinder along y of height 1 and the band's radius (engine/bands.ts). */
function strand(prop: PropSpec, material?: THREE.Material): THREE.Mesh {
  material ??= new THREE.MeshStandardMaterial({
    color: new THREE.Color().setRGB(72 / 255, 76 / 255, 84 / 255, THREE.SRGBColorSpace),
    roughness: 0.8,
    metalness: 0,
  });
  const mesh = new THREE.Mesh(new THREE.CylinderGeometry(prop.radius, prop.radius, 1, 16), material);
  mesh.name = "band";
  mesh.visible = false;
  return mesh;
}

/** The props of a setup of a motion file, drawn as the setup files draw theirs (rig/shots.yaml `prop_color`). */
export function propsOf(name: string, props: PropSpec[]): THREE.Group {
  const group = new THREE.Group();
  group.name = name;
  group.visible = false;
  const color = new THREE.Color().setRGB(72 / 255, 76 / 255, 84 / 255, THREE.SRGBColorSpace);
  const material = new THREE.MeshStandardMaterial({ color, roughness: 0.8, metalness: 0 });
  for (const prop of props) {
    if (prop.kind === "ring") {
      // a node at `at` holding the ring and its strap as they hang, as the setup files hold them (engine/rings.ts)
      const node = new THREE.Group();
      node.name = prop.id;
      node.position.fromArray(prop.at);
      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(prop.radius, prop.tube, 16, 48).rotateY(Math.PI / 2),
        material,
      );
      ring.name = "ring";
      ring.position.set(0, -(prop.strap! + prop.radius!), 0);
      const band = new THREE.BoxGeometry(STRAP.thickness, prop.strap, STRAP.width).translate(0, -prop.strap! / 2, 0);
      const strap = new THREE.Mesh(band, material);
      strap.name = "strap";
      node.add(ring, strap);
      group.add(node);
      continue;
    }
    if (prop.kind === "band") {
      // an empty node at `at`, as the setup files hold it; the strand, drawn between its ends (engine/bands.ts)
      const node = new THREE.Group();
      node.name = prop.id;
      node.position.fromArray(prop.at);
      node.add(strand(prop, material));
      group.add(node);
      continue;
    }
    const geometry =
      prop.kind === "box"
        ? new THREE.BoxGeometry(...prop.size!)
        : new THREE.CylinderGeometry(prop.radius, prop.radius, prop.length, 32);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = prop.id;
    mesh.position.fromArray(prop.at);
    if (prop.axis === "x") mesh.rotation.z = Math.PI / 2; // three.js builds a cylinder along y
    if (prop.axis === "z") mesh.rotation.x = Math.PI / 2;
    group.add(mesh);
  }
  return group;
}

/** Show the props of one setup, or none when `name` is null. */
export function showSetup(setups: Map<string, THREE.Group>, name: string | null) {
  for (const [id, group] of setups) group.visible = id === name;
}

// `map` carries the mode in its alpha (0 = not drawn by the cutout material); `veilMap` is opaque throughout.
function makeMaterials(map: THREE.Texture, veilMap: THREE.Texture, doubleSided = false): Materials {
  const side = doubleSided ? THREE.DoubleSide : THREE.FrontSide; // a fold of the lighter surface shows its own colour
  const opaque = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0, side });
  const cutout = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0, alphaTest: 0.5, side });
  // Translucent pass: drawn after a colour-less depth pre-pass so a layer never blends with itself.
  const veil = new THREE.MeshStandardMaterial({
    map: veilMap,
    roughness: 0.75,
    metalness: 0,
    side,
    transparent: true,
    opacity: 0.22,
    depthWrite: false,
    depthFunc: THREE.LessEqualDepth,
  });
  const depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, transparent: true });
  return { opaque, cutout, veil, depthOnly };
}

// Same geometry and skeleton as `mesh`, drawn with another material.
function twin(mesh: THREE.SkinnedMesh, material: THREE.Material): THREE.SkinnedMesh {
  const copy = new THREE.SkinnedMesh(mesh.geometry, material);
  copy.position.copy(mesh.position);
  copy.quaternion.copy(mesh.quaternion);
  copy.scale.copy(mesh.scale);
  copy.frustumCulled = false;
  copy.visible = false;
  mesh.parent!.add(copy);
  copy.bind(mesh.skeleton, mesh.bindMatrix);
  return copy;
}

export function setLayerVisibility(model: Model, flags: Record<string, boolean>) {
  for (const [id, on] of Object.entries(flags)) {
    if (model.layers[id]) model.layers[id].visible = !!on;
  }
  applyVisibility(model);
}

function applyVisibility(model: Model) {
  for (const l of Object.values(model.layers)) {
    l.mesh.visible = l.visible;
    l.prepassMesh.visible = l.veilMesh.visible = l.visible && l.veiled;
  }
}

// normal: everything opaque, or with `cut` every layer omits the cells hidden by fat, including bones.
// isolate: only soft layers use the cutout.
// xray: the same, plus every soft layer once more as a translucent veil (depth pre-pass, then blended);
// at opacity 0 there is no veil, so it is drawn exactly like isolate.
export function setMode(model: Model, mode: Mode, opacity: number, cut = false) {
  let slot = 10;
  for (const l of Object.values(model.layers)) {
    const soft = SOFT_LAYERS.has(l.id);
    l.veil.opacity = opacity;
    const cutout = mode === "normal" ? cut : soft;
    l.mesh.material = cutout ? l.cutout : l.opaque;
    l.veiled = soft && mode === "xray" && opacity > 0;
    if (l.veiled) {
      l.prepassMesh.renderOrder = slot++;
      l.veilMesh.renderOrder = slot++;
    }
  }
  applyVisibility(model);
}

// Pose from a clip at a time (seconds), a static pose from the metadata, or the rest pose when both are null.
export function setPose(model: Model, clip: string | null, time: number, pose: Pose | null = null) {
  model.mixer.stopAllAction();
  model.bones.forEach((b, i) => {
    b.position.copy(model.rest[i].p);
    b.quaternion.copy(model.rest[i].q);
    b.scale.copy(model.rest[i].s);
  });
  if (clip) {
    const clipData = model.clips.get(clip);
    if (!clipData) throw new Error(`unknown clip ${clip}`);
    // once, so that a clip that does not loop shows its last frame at its end; the viewer loops by itself
    model.mixer.clipAction(clipData).setLoop(THREE.LoopOnce, 1).play().clampWhenFinished = true;
    model.mixer.setTime(time);
  } else if (pose) {
    for (const [name, q] of Object.entries(pose.rotations)) model.boneByName.get(name)!.quaternion.fromArray(q);
    model.root.position.add(_v.fromArray(pose.rootTranslation));
  }
  model.scene.updateMatrixWorld(true);
  for (const l of Object.values(model.layers)) l.mesh.skeleton.update();
}

/**
 * A clip from frames placed by the runtime (`playClip`): the local rotation of every joint (in the order of
 * `joints`) and the root translation of each frame, played as the GLB's clips are, linearly between frames.
 */
export function framesClip(
  model: Model,
  name: string,
  joints: string[],
  frames: { times: number[]; rotations: THREE.Quaternion[][]; rootTranslation: Vec3[] },
): THREE.AnimationClip {
  const { times, rotations, rootTranslation } = frames;
  const tracks: THREE.KeyframeTrack[] = joints.map(
    (joint, j) =>
      new THREE.QuaternionKeyframeTrack(
        `${joint}.quaternion`,
        times,
        rotations.flatMap((frame) => frame[j].toArray()),
      ),
  );
  const rest = model.rest[model.bones.indexOf(model.root)].p;
  const at = rootTranslation.flatMap((t) => [rest.x + t[0], rest.y + t[1], rest.z + t[2]]);
  tracks.push(new THREE.VectorKeyframeTrack(`${model.root.name}.position`, times, at));
  return new THREE.AnimationClip(name, times.at(-1), tracks);
}

// World positions of the given vertices of a layer after skinning; all vertices when `indices` is omitted.
export function skinnedPositions(model: Model, layer: string, indices?: number[] | null): number[][] {
  const mesh = model.layers[layer].mesh;
  indices ??= Array.from({ length: mesh.geometry.attributes.position.count }, (_, i) => i);
  return indices.map((i) => {
    mesh.getVertexPosition(i, _v);
    mesh.localToWorld(_v);
    return [_v.x, _v.y, _v.z];
  });
}

/** Rotation of every bone and the root's offset from its rest position: whatever is shown right now. */
export function currentPose(model: Model): Pose {
  const rotations = Object.fromEntries(model.bones.map((b) => [b.name, b.quaternion.toArray() as Quat]));
  const i = model.bones.indexOf(model.root);
  return { rotations, rootTranslation: model.root.position.clone().sub(model.rest[i].p).toArray() as Vec3 };
}

/** Height of the lowest point of the posed figure, from every `stride`-th vertex of every layer but the cover's. */
export function lowestPoint(model: Model, stride = 11): number {
  let lowest = Infinity;
  for (const { mesh, cover } of Object.values(model.layers)) {
    if (cover) continue; // the pipeline places the figure by the layers beneath (ADR 44)
    const count = mesh.geometry.attributes.position.count;
    for (let i = 0; i < count; i += stride) {
      mesh.getVertexPosition(i, _v);
      lowest = Math.min(lowest, mesh.localToWorld(_v).y);
    }
  }
  return lowest;
}

/** Where the joints of the posed figure are. */
export const jointsAt = (model: Model) => model.bones.map((b) => b.getWorldPosition(new THREE.Vector3()));

/** Box around the posed figure: its joints, widened by a hand's breadth for the flesh around them. */
export const figureBox = (model: Model) => new THREE.Box3().setFromPoints(jointsAt(model)).expandByScalar(0.12);

/**
 * World position of a vertex in the rest pose. Computed through the skeleton, because the compressed GLB
 * keeps its dequantisation in the inverse bind matrices.
 */
export function restPosition(model: Model, layer: string, vertex: number): Vec3 {
  const saved = model.bones.map((b) => [b.position.clone(), b.quaternion.clone(), b.scale.clone()] as const);
  const put = (i: number, [p, q, s]: readonly [THREE.Vector3, THREE.Quaternion, THREE.Vector3]) => {
    model.bones[i].position.copy(p);
    model.bones[i].quaternion.copy(q);
    model.bones[i].scale.copy(s);
  };
  model.rest.forEach((r, i) => put(i, [r.p, r.q, r.s]));
  model.scene.updateMatrixWorld(true);
  const mesh = model.layers[layer].mesh;
  const out = mesh.localToWorld(mesh.getVertexPosition(vertex, new THREE.Vector3())).toArray() as Vec3;
  saved.forEach((s, i) => put(i, s));
  model.scene.updateMatrixWorld(true);
  return out;
}
