import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { afterEach, beforeEach, vi } from "vitest";
import type { Skin, Surface } from "../engine/holds";
import type { Meta, MotionFile, Variant, Vec3 } from "../engine/meta";
import type { Model } from "../engine/model";
import { panesOf } from "../engine/panes";
import { createPaletteTexture } from "../engine/palette";
import type { Picker } from "../engine/pick";
import type { CameraState, View } from "../engine/view";
import type { Body, BodyId } from "../bodies";
import { Viewer } from "../state.svelte";
import type { FigureParts } from "./figure.svelte";
import type { Shelved } from "./files";

// The Viewer as state.test.ts and the tests in this folder build it. The built model's metadata (run the pipeline
// first); these tests skip without it. The viewer runs here without a GPU: figures without meshes, a view and pickers
// that only keep count.
const path = new URL("../../../unreleased/dist/human-muscle-rig.json", import.meta.url);
export const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

/** Storage, the colour scheme and the page stubbed for each test of the file that calls this. */
export function stubBrowser() {
  beforeEach(() => {
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {} });
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} }));
    vi.stubGlobal("document", { documentElement: { dataset: {}, classList: { toggle: () => {} } } });
    vi.stubGlobal("navigator", { language: "en" }); // whatever the machine speaks
    vi.stubGlobal("location", { href: "http://localhost:8080/" });
  });
  afterEach(() => vi.unstubAllGlobals());
}

// A skeleton with the metadata's joint names, a clip that turns one bone, and one fake layer per id.
function figure(meta: Meta, layers: string[]): Model {
  const bones = meta.joints.map((j) => Object.assign(new THREE.Bone(), { name: j.name }));
  const scene = new THREE.Group();
  scene.add(...bones);
  const turn = new THREE.QuaternionKeyframeTrack(
    "spine_01.quaternion",
    [0, 2],
    [0, 0, 0, 1, ...new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 1).toArray()],
  );
  const plain = new Set<string>(meta.plainHead?.layers.map((l) => l.id));
  // The cover hangs below the one contact vertex, which is 5 cm above the floor.
  const fake = (cover = false) => ({
    visible: true,
    skeleton: { bones, update() {} },
    geometry: {
      userData: {},
      index: new THREE.Uint16BufferAttribute([], 1), // no faces
      setIndex() {},
      attributes: {
        position: { count: 1 },
        uv: new THREE.Float32BufferAttribute([0, 0], 2),
        skinIndex: new THREE.Uint16BufferAttribute([0, 0, 0, 0], 4),
        skinWeight: new THREE.Float32BufferAttribute([1, 0, 0, 0], 4),
      },
    },
    getVertexPosition: (_: number, v: THREE.Vector3) => v.set(0, cover ? -0.02 : 0.05, 0),
    localToWorld: (v: THREE.Vector3) => v,
  });
  return {
    scene,
    layers: Object.fromEntries(
      layers.map((id) => {
        const cover = !!meta.layers.find((l) => l.id === id)?.cover || plain.has(id);
        const meshes = { mesh: fake(cover), prepassMesh: fake(), veilMesh: fake() };
        return [id, { id, cover, visible: true, ...meshes, opaque: {}, cutout: {}, veil: {} }];
      }),
    ),
    bones,
    rest: bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() })),
    boneByName: new Map(bones.map((b) => [b.name, b])),
    root: bones[0],
    mixer: new THREE.AnimationMixer(scene),
    clips: new Map([["turn", new THREE.AnimationClip("turn", 2, [turn])]]),
  } as unknown as Model;
}

/**
 * A figure's parts with figures without meshes and pickers that only keep count: the figure's second adapter, beside
 * the GLBs. `hits`: what each model's picker finds; `picks`: which models were drawn at each pick.
 */
export function figureParts(
  meta: Meta,
  start: Variant = "full",
  setups = new Map<string, THREE.Group>(),
  more: Partial<FigureParts> = {},
) {
  const figures = {
    full: figure(
      meta,
      [...meta.layers, ...(meta.plainHead?.layers ?? [])].map((l) => l.id),
    ),
    lite: figure(meta, ["body"]),
  };
  const on = () => (["full", "lite"] as const).filter((v) => figures[v].scene.visible && figures[v].scene.parent); // on stage
  const hits: Record<Variant, number | null> = { full: null, lite: null };
  const picks: Variant[][] = [];
  const picker = (v: Variant): Picker => ({
    sync: vi.fn(),
    cell: () => (picks.push(on()), hits[v]),
  });
  const pickers = { full: picker("full"), lite: picker("lite") };
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette);
  const files = { full: "full.glb", lite: "lite.glb" };
  const parts: FigureParts = { meta, files, figures, setups, palette, veilPalette, pickers, start, ...more };
  return { parts, figures, on, hits, picks, pickers, palette, veilPalette };
}

// A view that records what it is asked to draw: for each pane, the camera and which figures were on (`watch`: those
// of another figure too).
export function viewer(
  meta: Meta,
  start: Variant = "full",
  setups = new Map<string, THREE.Group>(),
  more: {
    body?: Body;
    bodies?: Body[];
    openOther?: (body: BodyId) => Promise<FigureParts>;
    motion?: MotionFile;
    surface?: Surface;
    library?: Shelved[];
  } = {},
) {
  const { bodies, openOther, ...own } = more;
  const { parts, figures, on, hits, picks, pickers, palette, veilPalette } = figureParts(meta, start, setups, own);
  let others = (): Variant[] => [];
  let split = false;
  const touched = {
    pane: 0,
    rays: [] as (number | undefined)[],
    picks,
    drawn: [] as Drawn[],
    fits: [] as THREE.Box3[],
    wholes: [] as THREE.Vector3[][],
  };
  let bounds = () => new THREE.Box3();
  const camera = new THREE.PerspectiveCamera();
  let target: Vec3 = [0, 1, 0];
  const view = {
    state: { dirty: false, camera },
    controls: { enabled: true },
    camera: () => ({ type: "perspective", position: camera.position.toArray(), target, fov: 35 }),
    shotView: () => ({ azimuth: 0, elevation: 0, center: [0, 1, 0], height: 2 }),
    split: (on: boolean) => (split = on),
    setBounds: (b: () => THREE.Box3) => (bounds = b),
    setRestored() {},
    fitBack: () => touched.fits.push(bounds()), // what the view would keep whole
    surround: (points: THREE.Vector3[]) => touched.wholes.push(points),
    reset: (_: THREE.Box3, mirrored: boolean) => camera.position.set(mirrored ? -1 : 1, 1, 3),
    panes: () => panesOf(100, 100, split),
    paneAt: () => touched.pane,
    pixel: () => ({ x: 0, y: 0, width: 1, height: 1 }),
    ray: (_x: number, _y: number, pane?: number) => {
      touched.rays.push(pane);
      return new THREE.Ray(new THREE.Vector3(0.9, 1.4, 5), new THREE.Vector3(0, 0, -1));
    },
    project: (points: unknown[]) => points.map(() => [0, 0]),
    render(each?: (pane: number) => void) {
      view.panes().forEach((_, pane) => {
        each?.(pane);
        const drawn = { pane, camera: view.state.camera, position: camera.position.toArray(), figures: on() };
        touched.drawn.push({ ...drawn, others: others() });
      });
    },
    resize() {},
    setLook() {},
    setCamera: (s: CameraState) => (camera.position.set(...s.position), (target = s.target)),
    dispose() {},
  } as unknown as View;
  const canvas = { clientWidth: 100, clientHeight: 100 } as HTMLCanvasElement;
  new THREE.Scene().add(figures.full.scene, figures.lite.scene, ...setups.values());
  const v = new Viewer({ ...parts, canvas, view, bodies, openOther });
  return {
    v,
    figures,
    hits, // what each model's picker finds
    pickers,
    palette,
    veilPalette,
    touched,
    camera,
    // a click in a pane, where the picker of the model drawn there finds `cell`
    click: (cell: number | null, pane = 0) => {
      touched.pane = pane;
      hits[v.compare ? (["full", "lite"] as const)[pane] : v.figure.variant] = cell;
      v.click(0, 0);
    },
    /** Record which models of another figure are on in each pane drawn. */
    watch: (on: () => Variant[]) => (others = on),
  };
}

export const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
export const FEMALE: Body = { id: "female", metadata: "human-muscle-rig.female.json" };

/**
 * A viewer of the male body, and the female body's figure it loads when that is asked for (`load` may hold it back or
 * fail). `posed`: both with the examples and the surfaces they rest with, and he with a library file.
 */
export function pair(
  m: Meta,
  load: (parts: FigureParts) => Promise<FigureParts> = async (parts) => parts,
  { posed = false, hers: her = m }: { posed?: boolean; hers?: Meta } = {},
) {
  vi.stubGlobal("requestAnimationFrame", () => 1);
  vi.stubGlobal("cancelAnimationFrame", () => {});
  const data = posed ? { motion: examples!, surface: (name: string) => surfaces![name] } : {};
  const hers = figureParts(her, "full", undefined, { body: FEMALE, ...data });
  const text = JSON.stringify({ poses: { arch: { angles: { spine_02: { flexion: 10 } } } } });
  const openOther = vi.fn(() => load(hers.parts));
  const his = viewer(m, "full", undefined, {
    body: MALE,
    bodies: [MALE, FEMALE],
    openOther,
    library: posed ? [{ name: "his.json", text }] : [],
    ...data,
  });
  his.watch(hers.on);
  return { his, hers, openOther };
}

interface Drawn {
  pane: number;
  camera: THREE.Camera;
  position: number[];
  figures: Variant[];
  others: Variant[];
}

export const cellOf = (meta: Meta, id: string) => meta.structures.find((s) => s.id === id)!.cell;

// RGB of a cell at full shade (the last row), from a palette texture.
export function colour(meta: Meta, texture: THREE.DataTexture, cell: number) {
  const { width, rows, cellPixels } = meta.palette;
  const i = ((rows - 1) * width + cell * cellPixels) * 4;
  return [...(texture.image.data as Uint8Array).slice(i, i + 3)];
}

// The examples as a motion file and the surfaces the pipeline rests the figure with, for the motion files and the holds
// of the own pose; null where the pipeline has not made them.
const built = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
export const examples: MotionFile | null = meta?.files.motion
  ? built(`../../../unreleased/dist/${meta.files.motion}`)
  : null;
export const surfaces: Record<string, Skin> | null = (() => {
  const [held, floor] = [built("../../../build/verify/holds.json"), built("../../../build/verify/motion.json")];
  return held && floor ? { ...floor.surfaces, ...held.surfaces } : null;
})();

export const bone = (figure: Model, name: string) => figure.boneByName.get(name)!.quaternion;
