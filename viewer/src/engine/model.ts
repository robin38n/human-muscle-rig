import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { Forms } from "./forms";
import { type Head, type Meta, type Mode, type Pose, type Quat, type Variant, type Vec3, withoutOn } from "./meta";
import { shaded } from "./occluded";
import { SOFT_LAYERS } from "./palette";

export const SHADE_LAYER = 3;

const LITE_LINE = 0.01;

const _v = new THREE.Vector3();

interface Materials {
  opaque: THREE.MeshStandardMaterial;
  cutout: THREE.MeshStandardMaterial;
  veil: THREE.MeshStandardMaterial;
  depthOnly: THREE.MeshBasicMaterial;
}

export interface ModelLayer extends Materials {
  id: string;
  of: string;
  beside: boolean;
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
  /** What moves its vertices beside the bones, for the bones as they stand. */
  forms?: Forms;
}

function skinnedOf(scene: THREE.Group): THREE.SkinnedMesh[] {
  const found: THREE.SkinnedMesh[] = [];
  scene.traverse((o) => o instanceof THREE.SkinnedMesh && found.push(o));
  return found;
}

function nameStructures({ attributes }: THREE.BufferGeometry, meta: Meta) {
  const { cells } = meta.palette;
  const names = new Uint16Array(cells);
  for (const s of meta.structures) if (SOFT_LAYERS.has(s.layer)) names[s.cell] = s.cell + 1;
  const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
  for (const patch of meta.patches ?? []) names[patch.cell] = names[cellOf.get(patch.covering)!];
  const { uv } = attributes;
  const of = new Uint8Array(2 * uv.count);
  for (let i = 0; i < uv.count; i++) {
    const name = names[Math.floor(uv.getX(i) * cells)];
    [of[2 * i], of[2 * i + 1]] = [name & 255, name >> 8];
  }
  attributes.structure = new THREE.BufferAttribute(of, 2, true);
}

function layerOf(
  meta: Meta,
  { id, with: of = id }: { id: string; with?: string },
  mesh: THREE.SkinnedMesh,
  materials: Materials,
  beside: boolean,
): ModelLayer {
  mesh.boundingSphere = sphereAtRest(mesh);
  mesh.frustumCulled = false;
  mesh.name = id;
  mesh.layers.enable(SHADE_LAYER);
  nameStructures(mesh.geometry, meta);
  return {
    id,
    of,
    beside,
    mesh,
    visible: !beside,
    veiled: false,
    ...materials,
    prepassMesh: twin(mesh, materials.depthOnly),
    veilMesh: twin(mesh, materials.veil),
  };
}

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
  const skinned = skinnedOf(gltf.scene);
  const lite = variant === "lite" ? meta.variants?.lite : undefined;
  if (variant === "lite" && !lite) throw new Error("the metadata describes no lighter model");
  const byIndex = [...(lite?.layers ?? meta.layers)].sort((a, b) => a.index - b.index);
  if (skinned.length !== byIndex.length) {
    throw new Error(`GLB has ${skinned.length} skinned meshes, metadata lists ${byIndex.length} layers`);
  }

  const layers: Record<string, ModelLayer> = {};
  gltf.scene.updateMatrixWorld(true);
  const boneByName = new Map(skinned[0].skeleton.bones.map((b) => [b.name, b]));
  const meshes = new Map(skinned.map((mesh, i) => [byIndex[i].id, mesh]));
  const forms = !lite && meta.shapes && new Forms(meta.shapes, meta.layers, meshes, boneByName);
  skinned.forEach((mesh, i) => {
    const materials = makeMaterials(palette, veilPalette, lite?.doubleSided);
    if (lite) mesh.userData.line = LITE_LINE;
    layers[byIndex[i].id] = layerOf(meta, byIndex[i], mesh, materials, false);
  });

  const bones: THREE.Bone[] = [];
  gltf.scene.traverse((o) => o instanceof THREE.Bone && bones.push(o));
  const rest = bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() }));
  const root = boneByName.get(meta.joints.find((j) => j.parent === null)!.name)!;

  const mixer = new THREE.AnimationMixer(gltf.scene);
  for (const clip of gltf.animations)
    clip.tracks = clip.tracks.filter((t) => !t.name.endsWith(".morphTargetInfluences"));
  const clips = new Map(gltf.animations.map((c) => [c.name, c]));
  return { scene: gltf.scene, layers, bones, rest, boneByName, root, mixer, clips, forms: forms || undefined };
}

export function placeAtRest({ skeleton: { bones, boneInverses }, bindMatrix }: THREE.SkinnedMesh): THREE.Matrix4 {
  return bones[0].matrixWorld.clone().multiply(boneInverses[0]).multiply(bindMatrix);
}

const sphereAtRest = (mesh: THREE.SkinnedMesh) => mesh.geometry.boundingSphere!.clone().applyMatrix4(placeAtRest(mesh));

export interface Beside {
  file: string;
  layers: { id: string; index: number; with?: string }[];
}

export async function loadBeside(
  base: string,
  { file, layers }: Beside,
  progress?: (share: number) => void,
  asked = fetch(base + file),
): Promise<THREE.SkinnedMesh[]> {
  const bytes = await bytesOf(base + file, asked, progress);
  const parts = skinnedOf((await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(bytes, "")).scene);
  if (parts.length !== layers.length) throw new Error(`${file} has ${parts.length} parts, not ${layers.length}`);
  return parts;
}

export function addBeside(
  model: Model,
  meta: Meta,
  { layers }: Beside,
  parts: THREE.SkinnedMesh[],
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
) {
  const beside = Object.values(model.layers)[0].mesh.parent!;
  for (const layer of layers) {
    const mesh = parts[layer.index];
    const bones = mesh.skeleton.bones.map((b) => model.boneByName.get(b.name)!);
    const skeleton = new THREE.Skeleton(bones, mesh.skeleton.boneInverses);
    beside.add(mesh);
    mesh.bind(skeleton, mesh.bindMatrix);
    model.layers[layer.id] = layerOf(meta, layer, mesh, makeMaterials(palette, veilPalette), true);
  }
  // the complete model's limbs, for the checks: the face has no shapes
  const shaped = meta.shapes ? meta.layers.filter((l) => l.shapes && layers.some((own) => own.id === l.id)) : [];
  const meshes = new Map(shaped.map((l) => [l.id, model.layers[l.id].mesh]));
  if (shaped.length) model.forms = new Forms(meta.shapes!, shaped, meshes, model.boneByName);
  applyVisibility(model);
}

export function leaveOut(model: Model, meta: Meta, head: Head, hidden: ReadonlySet<number> = new Set()) {
  const replaced = new Set(withoutOn(meta, head));
  const cells = new Set([...hidden, ...meta.structures.filter((s) => replaced.has(s.id)).map((s) => s.cell)]);
  for (const { mesh } of Object.values(model.layers)) {
    const now = [...cells].sort((a, b) => a - b).join();
    const { geometry } = mesh;
    const kept = geometry.userData as { whole?: THREE.BufferAttribute; without?: string; cells?: Uint16Array };
    const whole = (kept.whole ??= geometry.index!);
    if ((kept.without ??= "") === now) continue;
    kept.without = now;
    const cellOf = (kept.cells ??= faceCells(geometry, meta.palette.cells));
    const stays = Uint8Array.from({ length: meta.palette.cells }, (_, cell) => +!cells.has(cell));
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

function faceCells({ index, attributes: { uv } }: THREE.BufferGeometry, cells: number): Uint16Array {
  const of = new Uint16Array(index!.count / 3);
  for (let face = 0; face < of.length; face++) of[face] = Math.floor(uv.getX(index!.getX(3 * face)) * cells);
  return of;
}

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

const LIT = "#include <normal_fragment_begin>";
const AS_ITS_FRONT = THREE.ShaderChunk.normal_fragment_begin.replace("normal *= faceDirection;", "");

export function litAsItsFront(shader: { fragmentShader: string }) {
  shader.fragmentShader = shader.fragmentShader.replace(LIT, () => AS_ITS_FRONT);
}

function makeMaterials(map: THREE.Texture, veilMap: THREE.Texture, doubleSided = false): Materials {
  const side = doubleSided ? THREE.DoubleSide : THREE.FrontSide;
  const opaque = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0, side });
  const cutout = new THREE.MeshStandardMaterial({ map, roughness: 0.75, metalness: 0, alphaTest: 0.5, side });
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
  if (doubleSided) for (const material of [opaque, cutout, veil]) material.onBeforeCompile = litAsItsFront;
  for (const material of [opaque, cutout]) shaded(material);
  const depthOnly = new THREE.MeshBasicMaterial({ map: veilMap, alphaTest: 0.5, colorWrite: false, transparent: true });
  return { opaque, cutout, veil, depthOnly };
}

export function sample(material: THREE.Material): THREE.SkinnedMesh {
  const none = new THREE.BufferGeometry();
  for (const name of ["position", "normal"]) none.setAttribute(name, new THREE.Float32BufferAttribute([], 3));
  return new THREE.SkinnedMesh(none, material);
}

export const sampleLayer = (doubleSided = false) =>
  sample(makeMaterials(new THREE.Texture(), new THREE.Texture(), doubleSided).opaque);

export const layersIn = ({ layers }: Model, material: (layer: ModelLayer) => THREE.Material): THREE.Group =>
  new THREE.Group().add(...Object.values(layers).map((l) => new THREE.SkinnedMesh(l.mesh.geometry, material(l))));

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

export function setMode(model: Model, mode: Mode, opacity: number, glass = false) {
  const slots = [...new Set(Object.values(model.layers).map((l) => l.of))];
  for (const l of Object.values(model.layers)) {
    const soft = SOFT_LAYERS.has(l.of);
    l.veil.opacity = opacity;
    l.mesh.material = soft && (mode !== "normal" || glass) ? l.cutout : l.opaque;
    l.veiled = soft && (mode === "xray" || glass) && opacity > 0;
    if (soft && mode !== "normal" && !l.veiled) l.mesh.layers.disable(SHADE_LAYER);
    else l.mesh.layers.enable(SHADE_LAYER);
    if (l.veiled) {
      l.prepassMesh.renderOrder = 10 + 2 * slots.indexOf(l.of);
      l.veilMesh.renderOrder = l.prepassMesh.renderOrder + 1;
    }
  }
  applyVisibility(model);
}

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
    model.mixer.clipAction(clipData).setLoop(THREE.LoopOnce, 1).play().clampWhenFinished = true;
    model.mixer.setTime(time);
  } else if (pose) {
    for (const [name, q] of Object.entries(pose.rotations)) model.boneByName.get(name)!.quaternion.fromArray(q);
    model.root.position.add(_v.fromArray(pose.rootTranslation));
  }
  model.scene.updateMatrixWorld(true);
  for (const l of Object.values(model.layers)) l.mesh.skeleton.update();
  model.forms?.update();
}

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

export function skinnedPositions(model: Model, layer: string, indices?: number[] | null): number[][] {
  const mesh = model.layers[layer].mesh;
  indices ??= Array.from({ length: mesh.geometry.attributes.position.count }, (_, i) => i);
  return indices.map((i) => {
    mesh.getVertexPosition(i, _v);
    mesh.localToWorld(_v);
    return [_v.x, _v.y, _v.z];
  });
}

export function currentPose(model: Model): Pose {
  const rotations = Object.fromEntries(model.bones.map((b) => [b.name, b.quaternion.toArray() as Quat]));
  const i = model.bones.indexOf(model.root);
  return { rotations, rootTranslation: model.root.position.clone().sub(model.rest[i].p).toArray() as Vec3 };
}

export function clipReader(model: Model, clip: string): (time: number) => Pose {
  const tracks = model.clips.get(clip)!.tracks.map((track) => {
    const [, name, what] = /^(.*)\.(\w+)$/.exec(track.name)!;
    const { createInterpolant } = track as unknown as { createInterpolant(): THREE.Interpolant };
    return { name, what, values: createInterpolant.call(track) };
  });
  const rest = model.rest[model.bones.indexOf(model.root)].p;
  return (time) => {
    const pose: Pose = { rotations: {}, rootTranslation: [0, 0, 0] };
    for (const { name, what, values } of tracks) {
      const [x, y, z, w] = Array.from(values.evaluate(time));
      if (what === "quaternion") pose.rotations[name] = [x, y, z, w];
      else if (what === "position" && name === model.root.name)
        pose.rootTranslation = [x - rest.x, y - rest.y, z - rest.z];
    }
    return pose;
  };
}

/**
 * Height of the lowest point of the posed figure, from every 11th vertex of every layer but the face's: without the shapes,
 * as the pipeline places it.
 */
export function lowestPoint(model: Model): number {
  let lowest = Infinity;
  model.forms?.still();
  for (const { mesh, beside } of Object.values(model.layers)) {
    if (beside) continue;
    const count = mesh.geometry.attributes.position.count;
    for (let i = 0; i < count; i += 11) {
      mesh.getVertexPosition(i, _v);
      lowest = Math.min(lowest, mesh.localToWorld(_v).y);
    }
  }
  return lowest;
}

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
