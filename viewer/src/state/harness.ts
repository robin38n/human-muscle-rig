import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { afterEach, beforeEach, vi } from "vitest";
import type { Skin, Surface } from "../engine/holds";
import type { Meta, MotionFile, Variant } from "../engine/meta";
import type { Model } from "../engine/model";
import { panesOf } from "../engine/panes";
import { createPaletteTexture } from "../engine/palette";
import type { Picker } from "../engine/pick";
import type { View } from "../engine/view";
import type { Body, BodyId } from "../bodies";
import { type Partner, Viewer } from "../state.svelte";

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
  // a mesh of one vertex 5 cm above the floor, for setting the figure down
  const fake = () => ({
    visible: true,
    skeleton: { update() {} },
    geometry: { attributes: { position: { count: 1 } } },
    getVertexPosition: (_: number, v: THREE.Vector3) => v.set(0, 0.05, 0),
    localToWorld: (v: THREE.Vector3) => v,
  });
  return {
    scene,
    layers: Object.fromEntries(
      layers.map((id) => [id, { id, visible: true, mesh: fake(), prepassMesh: fake(), veilMesh: fake(), veil: {} }]),
    ),
    bones,
    rest: bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() })),
    boneByName: new Map(bones.map((b) => [b.name, b])),
    root: bones[0],
    mixer: new THREE.AnimationMixer(scene),
    clips: new Map([["turn", new THREE.AnimationClip("turn", 2, [turn])]]),
  } as unknown as Model;
}

// A view that records what it is asked to draw: for each pane, the camera and which figures were on.
export function viewer(
  meta: Meta,
  start: Variant = "full",
  setups = new Map<string, THREE.Group>(),
  more: {
    body?: Body;
    bodies?: Body[];
    openPartner?: (body: BodyId) => Promise<Partner>;
    motion?: MotionFile;
    surface?: Surface;
    library?: { name: string; text: string }[];
  } = {},
) {
  const figures = { full: figure(meta, ["muscles", "bones"]), lite: figure(meta, ["body"]) };
  const on = () => (["full", "lite"] as const).filter((v) => figures[v].scene.visible);
  let split = false;
  const touched = {
    pane: 0,
    rays: [] as (number | undefined)[],
    picks: [] as Variant[][],
    drawn: [] as Drawn[],
    fits: [] as THREE.Box3[],
  };
  let bounds = () => new THREE.Box3();
  const camera = new THREE.PerspectiveCamera();
  const view = {
    state: { dirty: false, camera },
    controls: { enabled: true },
    camera: () => ({ type: "perspective", position: camera.position.toArray(), target: [0, 1, 0], fov: 35 }),
    shotView: () => ({ azimuth: 0, elevation: 0, center: [0, 1, 0], height: 2 }),
    split: (on: boolean) => (split = on),
    setBounds: (b: () => THREE.Box3) => (bounds = b),
    fitBack: () => touched.fits.push(bounds()), // what the view would keep whole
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
        touched.drawn.push({ pane, camera: view.state.camera, position: camera.position.toArray(), figures: on() });
      });
    },
    resize() {},
    setLook() {},
    setCamera() {},
    dispose() {},
  } as unknown as View;
  const hits: Record<Variant, number | null> = { full: null, lite: null };
  const picker = (v: Variant): Picker => ({
    sync: vi.fn(),
    cell: () => (touched.picks.push(on()), hits[v]),
  });
  const pickers = { full: picker("full"), lite: picker("lite") };
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette);
  const v = new Viewer({
    meta,
    files: { full: "full.glb", lite: "lite.glb" },
    canvas: { clientWidth: 100, clientHeight: 100 } as HTMLCanvasElement,
    figures,
    setups,
    view,
    palette,
    veilPalette,
    pickers,
    start,
    ...more,
  });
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
      hits[v.compare ? (["full", "lite"] as const)[pane] : v.variant] = cell;
      v.click(0, 0);
    },
  };
}

interface Drawn {
  pane: number;
  camera: THREE.Camera;
  position: number[];
  figures: Variant[];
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
