import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import type { Head, Meta, Mode, Pose, Quat, Variant, Vec3 } from "./meta";

// The pipeline's skin checks run this file in Node as it stands (tools/viewer-skin-check.mjs) and are kept by it alone
// (pipeline/runtime.py, ENGINE): of the viewer it takes types and nothing that runs.

/** The three.js layer of what throws a shadow (shade.ts), besides being drawn. */
export const SHADE_LAYER = 3;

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

// The bytes of a GLB that was `asked` for. `progress` hears the share that is there (0 to 1), a hundredth at a time, of the
// length the file itself gives in its header: a server that packs it on its way tells the packed one.
async function bytesOf(url: string, asked: Promise<Response>, progress?: (share: number) => void) {
  const answer = await asked;
  if (!answer.ok) throw new Error(`${url} not found (${answer.status})`);
  if (!progress) return answer.arrayBuffer();
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let there = 0;
  let length = 0;
  let told = 0;
  for (const reader = answer.body!.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) return new Blob(parts).arrayBuffer();
    if (!parts.length && value.length >= 12) length = new DataView(value.buffer, value.byteOffset).getUint32(8, true);
    parts.push(value);
    there += value.length;
    if (!length || there < (told + 0.01) * length) continue;
    told = Math.min(1, there / length);
    progress(told);
  }
}

// Load the GLB of a variant and give every layer its own materials, all sharing the palette texture. `asked`: the answer
// to it, where that is on its way already.
export async function loadModel(
  url: string,
  meta: Meta,
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
  variant: Variant = "full",
  progress?: (share: number) => void,
  asked = fetch(url),
): Promise<Model> {
  const bytes = await bytesOf(url, asked, progress);
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(bytes, "");
  const skinned: THREE.SkinnedMesh[] = [];
  gltf.scene.traverse((o) => o instanceof THREE.SkinnedMesh && skinned.push(o));
  const lite = variant === "lite" ? meta.variants?.lite : undefined;
  if (variant === "lite" && !lite) throw new Error("the metadata describes no lighter model");
  // a cover with a file of its own (`besides`) is in a complete file only
  const parted = !!meta.files.coverMeshopt && skinned.length < meta.layers.length;
  const own = lite?.layers ?? meta.layers.filter((l) => !parted || !l.cover);
  const byIndex = [...own].sort((a, b) => a.index - b.index);
  if (skinned.length !== byIndex.length) {
    throw new Error(`GLB has ${skinned.length} skinned meshes, metadata lists ${byIndex.length} layers`);
  }

  const layers: Record<string, ModelLayer> = {};
  const cover = new Set(meta.layers.filter((l) => l.cover).map((l) => l.id));
  gltf.scene.updateMatrixWorld(true);
  skinned.forEach((mesh, i) => {
    const id = byIndex[i].id;
    mesh.boundingSphere = sphereAtRest(mesh);
    mesh.frustumCulled = false;
    mesh.name = id;
    mesh.layers.enable(SHADE_LAYER);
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

/** Where the vertices of a skinned mesh are in the world with its bones at rest: every bone takes one to the same place. */
export function placeAtRest({ skeleton: { bones, boneInverses }, bindMatrix }: THREE.SkinnedMesh): THREE.Matrix4 {
  return bones[0].matrixWorld.clone().multiply(boneInverses[0]).multiply(bindMatrix);
}

// The sphere the renderer sorts a mesh by, from the bounds in the file: without one it would pose every vertex to find it.
const sphereAtRest = (mesh: THREE.SkinnedMesh) => mesh.geometry.boundingSphere!.clone().applyMatrix4(placeAtRest(mesh));

/** A file that lies beside the figure's, and the layers that its parts are: the cover, or the head without a face. */
export interface Beside {
  part: "cover" | "head";
  file: string;
  layers: { id: string; index: number }[];
}

/** What lies beside the figure in files of its own. */
export function besides({ files, layers, plainHead }: Meta): Beside[] {
  const cover = layers.filter((l) => l.cover).sort((a, b) => a.index - b.index);
  const found: Beside[] = [];
  if (files.coverMeshopt)
    found.push({ part: "cover", file: files.coverMeshopt, layers: cover.map(({ id }, index) => ({ id, index })) });
  if (plainHead) found.push({ part: "head", file: plainHead.files.glb, layers: plainHead.layers });
  return found;
}

/** The parts of such a file. */
export async function loadBeside(
  base: string,
  { file, layers }: Beside,
  progress?: (share: number) => void,
  asked = fetch(base + file),
): Promise<THREE.SkinnedMesh[]> {
  const bytes = await bytesOf(base + file, asked, progress);
  const { scene } = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(bytes, "");
  const parts: THREE.SkinnedMesh[] = [];
  scene.traverse((o) => o instanceof THREE.SkinnedMesh && parts.push(o));
  if (parts.length !== layers.length) throw new Error(`${file} has ${parts.length} parts, not ${layers.length}`);
  return parts;
}

/** The `parts` of a file beside the figure's as more layers of the full model, on its bones and hidden until asked for. */
export function addBeside(
  model: Model,
  meta: Meta,
  { layers }: Beside,
  parts: THREE.SkinnedMesh[],
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
) {
  const beside = Object.values(model.layers)[0].mesh.parent!;
  for (const { id, index } of layers) {
    const mesh = parts[index];
    const bones = mesh.skeleton.bones.map((b) => model.boneByName.get(b.name)!);
    const skeleton = new THREE.Skeleton(bones, mesh.skeleton.boneInverses); // the compressed model's have its scale in
    beside.add(mesh);
    mesh.bind(skeleton, mesh.bindMatrix);
    mesh.boundingSphere = sphereAtRest(mesh);
    mesh.frustumCulled = false;
    mesh.name = id;
    mesh.layers.enable(SHADE_LAYER);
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
  // in one order, whichever file was there first: the veils are drawn by it
  const own = [...meta.layers].sort((a, b) => a.index - b.index);
  const order = [...own, ...(meta.plainHead?.layers ?? [])].map((l) => l.id);
  model.layers = Object.fromEntries(order.filter((id) => model.layers[id]).map((id) => [id, model.layers[id]]));
  applyVisibility(model);
}

/**
 * Draw the full model with its face or without, and without the structures of some cells: their faces are left out of its
 * meshes, so that in no view mode anything of them is seen, veiled or picked, and they throw no shadow. The plain head
 * stands for those the metadata names.
 */
export function leaveOut(model: Model, meta: Meta, head: Head, hidden: ReadonlySet<number> = new Set()) {
  const replaced = new Set(head === "plain" ? meta.plainHead?.replaces : []);
  const cells = new Set([...hidden, ...meta.structures.filter((s) => replaced.has(s.id)).map((s) => s.cell)]);
  for (const { id, mesh } of Object.values(model.layers)) {
    const gone = id === "head" || id === "head_skin" ? hidden : cells; // the plain head stays where it stands for others
    const now = [...gone].sort((a, b) => a - b).join();
    const { geometry } = mesh;
    const kept = geometry.userData as { whole?: THREE.BufferAttribute; without?: string; cells?: Uint16Array };
    const whole = (kept.whole ??= geometry.index!);
    if ((kept.without ??= "") === now) continue;
    kept.without = now;
    const cellOf = (kept.cells ??= faceCells(geometry, meta.palette.cells));
    const stays = Uint8Array.from({ length: meta.palette.cells }, (_, cell) => +!gone.has(cell));
    const all = whole.array;
    const index = all.slice();
    let count = 0;
    for (let i = 0; i < all.length; i += 3) {
      if (!stays[cellOf[i / 3]]) continue;
      index[count++] = all[i];
      index[count++] = all[i + 1];
      index[count++] = all[i + 2];
    }
    geometry.setIndex(count < all.length ? new THREE.BufferAttribute(index.slice(0, count), 1) : whole);
  }
}

// The cell of each face, by its first corner.
function faceCells({ index, attributes: { uv } }: THREE.BufferGeometry, cells: number): Uint16Array {
  const of = new Uint16Array(index!.count / 3);
  for (let face = 0; face < of.length; face++) of[face] = Math.floor(uv.getX(index!.getX(3 * face)) * cells);
  return of;
}

/**
 * The structures that lie deep, as cells: next to nothing of their surface is lit by the shade baked into the model, for
 * the others on them. Where one of those is taken away they are seen (engine/palette.ts).
 */
export function deepCells(model: Model, meta: Meta): ReadonlySet<number> {
  const { cells } = meta.palette;
  const all = new Uint32Array(cells);
  const lit = new Uint32Array(cells);
  for (const { mesh } of Object.values(model.layers)) {
    const { uv } = mesh.geometry.attributes;
    for (let i = 0; i < uv.count; i++) {
      const cell = Math.floor(uv.getX(i) * cells);
      all[cell]++;
      if (uv.getY(i) > 0.6) lit[cell]++;
    }
  }
  return new Set(meta.structures.map((s) => s.cell).filter((c) => lit[c] < 0.1 * all[c]));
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

/**
 * A mesh without a face, skinned as the layers are and drawn with `material`: three.js tells programs apart by the kind of
 * mesh, by which attributes it has and by its material, so that one made for this is the layers' too (`View.prepare`).
 */
export function sample(material: THREE.Material): THREE.SkinnedMesh {
  const none = new THREE.BufferGeometry();
  for (const name of ["position", "normal"]) none.setAttribute(name, new THREE.Float32BufferAttribute([], 3));
  return new THREE.SkinnedMesh(none, material);
}

/** One for the layers of a model that is still on its way, as they are drawn at the start. */
export const sampleLayer = (doubleSided = false) =>
  sample(makeMaterials(new THREE.Texture(), new THREE.Texture(), doubleSided).opaque);

/** The layers of a model as they are drawn with a material, for the programs to be made that this takes. */
export const layersIn = ({ layers }: Model, material: (layer: ModelLayer) => THREE.Material): THREE.Group =>
  new THREE.Group().add(...Object.values(layers).map((l) => new THREE.SkinnedMesh(l.mesh.geometry, material(l))));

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
  copy.boundingSphere = mesh.boundingSphere;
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
    if (soft && mode !== "normal" && !l.veiled)
      l.mesh.layers.disable(SHADE_LAYER); // what is not there throws no shadow
    else l.mesh.layers.enable(SHADE_LAYER);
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
