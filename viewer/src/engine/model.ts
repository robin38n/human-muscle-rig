import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import {
  type Head,
  type Meta,
  type Mode,
  type MorphRule,
  type Pose,
  type Quat,
  type Variant,
  type Vec3,
  withoutOn,
} from "./meta";
import { SOFT_LAYERS } from "./palette";

/** The three.js layer of what throws a shadow (shade.ts), besides being drawn. */
export const SHADE_LAYER = 3;

const _v = new THREE.Vector3();

interface Materials {
  opaque: THREE.MeshStandardMaterial;
  cutout: THREE.MeshStandardMaterial;
  veil: THREE.MeshStandardMaterial;
  depthOnly: THREE.MeshBasicMaterial;
}

export interface ModelLayer extends Materials {
  id: string;
  /** The layer it is shown with: itself, or the one a part of the face, the hair or the smooth head's skin goes with. */
  of: string;
  /** Beside the figure's own layers (`face`, `cover` of the metadata): left out of its lowest point. */
  cover: boolean;
  /** The rules of its mesh's morph targets, in their order. */
  morphs: MorphRule[];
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

/** The skinned meshes of a GLB in their order. */
function skinnedOf(scene: THREE.Group): THREE.SkinnedMesh[] {
  const found: THREE.SkinnedMesh[] = [];
  scene.traverse((o) => o instanceof THREE.SkinnedMesh && found.push(o));
  return found;
}

/** A skinned mesh as a layer of a model, with materials of its own that share the palette textures. */
function layerOf(
  { id, with: of = id }: { id: string; with?: string },
  mesh: THREE.SkinnedMesh,
  materials: Materials,
  cover: boolean,
  morphs: MorphRule[] = [],
): ModelLayer {
  mesh.frustumCulled = false;
  mesh.name = id;
  mesh.layers.enable(SHADE_LAYER);
  return {
    id,
    of,
    cover,
    morphs,
    mesh,
    visible: !cover,
    veiled: false,
    ...materials,
    prepassMesh: twin(mesh, materials.depthOnly),
    veilMesh: twin(mesh, materials.veil),
  };
}

// The bytes of a GLB. `progress` hears the share that is there (0 to 1), of the length the file itself gives in its
// header: a server that packs it on its way tells the packed one.
async function fetchGlb(url: string, progress?: (share: number) => void): Promise<ArrayBuffer> {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`${url} not found (${answer.status})`);
  if (!progress) return answer.arrayBuffer();
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let there = 0;
  let length = 0;
  for (const reader = answer.body!.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) return new Blob(parts).arrayBuffer();
    if (!parts.length && value.length >= 12) length = new DataView(value.buffer, value.byteOffset).getUint32(8, true);
    parts.push(value);
    there += value.length;
    if (length) progress(Math.min(1, there / length));
  }
}

// Load the GLB of a variant and give every layer its own materials, all sharing the palette texture.
export async function loadModel(
  url: string,
  meta: Meta,
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
  variant: Variant = "full",
  progress?: (share: number) => void,
): Promise<Model> {
  const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(await fetchGlb(url, progress), "");
  const skinned = skinnedOf(gltf.scene);
  const lite = variant === "lite" ? meta.variants?.lite : undefined;
  if (variant === "lite" && !lite) throw new Error("the metadata describes no lighter model");
  const byIndex = [...(lite?.layers ?? meta.layers)].sort((a, b) => a.index - b.index);
  if (skinned.length !== byIndex.length) {
    throw new Error(`GLB has ${skinned.length} skinned meshes, metadata lists ${byIndex.length} layers`);
  }

  const layers: Record<string, ModelLayer> = {};
  skinned.forEach((mesh, i) => {
    layers[byIndex[i].id] = layerOf(byIndex[i], mesh, makeMaterials(palette, veilPalette, lite?.doubleSided), false);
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

/**
 * Work out ahead what the renderer else does in the first frame that draws a model, for one that comes on while another
 * moves: a layer at a time, the page drawn between. The cover's are left to it, as they are off at first.
 */
export async function readyToDraw(model: Model) {
  for (const { mesh, cover } of Object.values(model.layers)) {
    if (cover) continue;
    mesh.computeBoundingSphere();
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

/** A file that lies beside the figure's, and the layers that its parts are. */
export interface Beside {
  file: string;
  layers: { id: string; index: number; with?: string; doubleSided?: boolean }[];
  morphs?: MorphRule[];
}

/** What lies beside the figure in files of its own: its face, and what covers both. */
export const besides = ({ face, cover }: Meta): Beside[] =>
  [face, cover].flatMap((entry) => (entry ? [{ ...entry, file: entry.files.glbMeshopt }] : []));

/** The parts of such files. */
export function loadBeside(base: string, files: Beside[]): Promise<THREE.SkinnedMesh[][]> {
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  return Promise.all(
    files.map(async ({ file, layers }) => {
      const parts = skinnedOf((await loader.loadAsync(base + file)).scene);
      if (parts.length !== layers.length) throw new Error(`${file} has ${parts.length} parts, not ${layers.length}`);
      return parts;
    }),
  );
}

/** The `parts` of `files` beside the figure's as more layers of it, on its bones and hidden until they are asked for. */
export function addBeside(
  model: Model,
  files: Beside[],
  parts: THREE.SkinnedMesh[][],
  palette: THREE.Texture,
  veilPalette: THREE.Texture,
) {
  const beside = Object.values(model.layers)[0].mesh.parent!;
  for (const [i, { layers, morphs }] of files.entries()) {
    for (const layer of layers) {
      const mesh = parts[i][layer.index];
      const bones = mesh.skeleton.bones.map((b) => model.boneByName.get(b.name)!);
      const skeleton = new THREE.Skeleton(bones, mesh.skeleton.boneInverses); // a compressed file has its scale in its own
      beside.add(mesh);
      mesh.bind(skeleton, mesh.bindMatrix);
      model.layers[layer.id] = layerOf(
        layer,
        mesh,
        makeMaterials(palette, veilPalette, layer.doubleSided),
        true,
        morphs,
      );
    }
  }
  applyVisibility(model);
  takeMorphs(model);
}

/** Give the skin of raised arms what joints alone cannot: how much of each morph target the pose shown takes. */
function takeMorphs(model: Model) {
  for (const { mesh, morphs } of Object.values(model.layers)) {
    morphs.forEach(({ joint, against, row, column }, i) => {
      const a = model.boneByName.get(against)!.matrixWorld.elements;
      const b = model.boneByName.get(joint)!.matrixWorld.elements;
      const [r, c] = [4 * row, 4 * column]; // where these columns of the two begin
      const entry = a[r] * b[c] + a[r + 1] * b[c + 1] + a[r + 2] * b[c + 2];
      mesh.morphTargetInfluences![i] = entry - (row === column ? 1 : 0);
    });
  }
}

/**
 * Draw the full model with one of its heads, and without the structures of some cells: the faces of those and of what
 * that head goes without are left out of its meshes, so that in no view mode anything of them is seen, veiled or picked,
 * and they throw no shadow.
 */
export function leaveOut(model: Model, meta: Meta, head: Head, hidden: ReadonlySet<number> = new Set()) {
  const replaced = new Set(withoutOn(meta, head));
  const cells = new Set([...hidden, ...meta.structures.filter((s) => replaced.has(s.id)).map((s) => s.cell)]);
  for (const { mesh } of Object.values(model.layers)) {
    const now = [...cells].sort((a, b) => a - b).join();
    const { geometry } = mesh;
    const kept = geometry.userData as { whole?: THREE.BufferAttribute; without?: string };
    const whole = (kept.whole ??= geometry.index!);
    if ((kept.without ??= "") === now) continue;
    kept.without = now;
    const uv = geometry.attributes.uv;
    const index: number[] = [];
    for (let i = 0; i < whole.count; i += 3) {
      const cell = Math.floor(uv.getX(whole.getX(i)) * meta.palette.cells);
      if (!cells.has(cell)) index.push(whole.getX(i), whole.getX(i + 1), whole.getX(i + 2));
    }
    const Indices = whole.array.constructor as Uint32ArrayConstructor;
    geometry.setIndex(index.length < whole.count ? new THREE.BufferAttribute(new Indices(index), 1) : whole);
  }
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

const LIT = "#include <normal_fragment_begin>";
const AS_ITS_FRONT = THREE.ShaderChunk.normal_fragment_begin.replace("normal *= faceDirection;", "");

/**
 * Lights a face met from behind by its normal as it is. Along every outline of a surface drawn from both sides some are,
 * for a pixel each: with their normal turned round they stood out as a row of dots.
 */
export function litAsItsFront(shader: { fragmentShader: string }) {
  shader.fragmentShader = shader.fragmentShader.replace(LIT, () => AS_ITS_FRONT);
}

// `map` carries the mode in its alpha (0 = not drawn by the cutout material); `veilMap` is opaque throughout.
function makeMaterials(map: THREE.Texture, veilMap: THREE.Texture, doubleSided = false): Materials {
  const side = doubleSided ? THREE.DoubleSide : THREE.FrontSide; // a fold of the lighter surface shows its own colour, a lock its underside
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
  if (doubleSided) for (const material of [opaque, cutout, veil]) material.onBeforeCompile = litAsItsFront;
  const depthOnly = new THREE.MeshBasicMaterial({ colorWrite: false, depthWrite: true, transparent: true });
  return { opaque, cutout, veil, depthOnly };
}

// Same geometry, skeleton and morphs as `mesh`, drawn with another material.
function twin(mesh: THREE.SkinnedMesh, material: THREE.Material): THREE.SkinnedMesh {
  const copy = new THREE.SkinnedMesh(mesh.geometry, material);
  copy.morphTargetInfluences = mesh.morphTargetInfluences;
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
  const slots = [...new Set(Object.values(model.layers).map((l) => l.of))]; // one veil for what is shown together
  for (const l of Object.values(model.layers)) {
    const soft = SOFT_LAYERS.has(l.of);
    l.veil.opacity = opacity;
    const cutout = mode === "normal" ? cut : soft;
    l.mesh.material = cutout ? l.cutout : l.opaque;
    l.veiled = soft && mode === "xray" && opacity > 0;
    if (soft && mode !== "normal" && !l.veiled)
      l.mesh.layers.disable(SHADE_LAYER); // what is not there throws no shadow
    else l.mesh.layers.enable(SHADE_LAYER);
    if (l.veiled) {
      l.prepassMesh.renderOrder = 10 + 2 * slots.indexOf(l.of);
      l.veilMesh.renderOrder = l.prepassMesh.renderOrder + 1;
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
  takeMorphs(model);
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
  takeMorphs(model);
  const mesh = model.layers[layer].mesh;
  const out = mesh.localToWorld(mesh.getVertexPosition(vertex, new THREE.Vector3())).toArray() as Vec3;
  saved.forEach((s, i) => put(i, s));
  model.scene.updateMatrixWorld(true);
  takeMorphs(model);
  return out;
}
