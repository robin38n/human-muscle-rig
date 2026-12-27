import * as THREE from "three";
import { afterEach, beforeEach, expect, vi } from "vitest";
import type { DebugState } from "../debug";
import { examples, meta, restedSurfaces } from "../engine/built";
import type { Surface } from "../engine/holds";
import { type Meta, type MotionFile, type Variant } from "../engine/meta";
import { type Model, SHADE_LAYER } from "../engine/model";
import { createPaletteTexture } from "../engine/palette";
import type { Picker } from "../engine/pick";
import type { Materials } from "../engine/props";
import { spanFor } from "../engine/sight";
import { type View, createView } from "../engine/view";
import type { Body, BodyId } from "../bodies";
import { Viewer } from "../state.svelte";
import type { FigureParts } from "./figure.svelte";
import type { Shelved } from "./files";

// The Viewer as state.test.ts and the tests in this folder build it, without a GPU: figures without meshes, a view whose
// renderer and pickers only keep count.
export { examples, meta };
// what the figure rests with, for the motion files and the holds of the own pose
export const surfaces = restedSurfaces();

class NoObserver {
  observe() {}
  disconnect() {}
}

/**
 * A canvas of a size, and a renderer that draws nothing on it but tells `drawn` of each picture asked of it, `cast` of each
 * shadow on the floor and `shaded` of each shade on the figure, with the size of its picture.
 */
export function blankCanvas(
  width: number,
  height: number,
  drawn: (camera: THREE.Camera) => void = () => {},
  cast: () => void = () => {},
  shaded: (width: number, height: number) => void = () => {},
) {
  const listens = { addEventListener() {}, removeEventListener() {} };
  const canvas = {
    ...{ clientWidth: width, clientHeight: height, width, height, style: {}, dataset: {}, ...listens },
    getBoundingClientRect: () => ({ left: 0, top: 0, width: canvas.clientWidth, height: canvas.clientHeight }),
  };
  const size = new THREE.Vector2();
  const viewport = new THREE.Vector4(0, 0, width, height);
  let target: THREE.WebGLRenderTarget | null = null; // what is drawn into, null for the canvas
  const card = { busy: false }; // with the picture drawn last
  const renderer = {
    ...{
      setPixelRatio() {},
      setScissor() {},
      setScissorTest() {},
      dispose() {},
      forceContextLoss() {},
      compile() {},
      compileAsync: async () => {},
      info: { programs: [] },
      getContext: () => ({
        ...{ UNSIGNALED: 0, fenceSync: () => ({}), deleteSync() {} },
        getSyncParameter: () => +!card.busy,
      }),
    },
    setViewport: (...at: [number, number, number, number]) => viewport.set(...at),
    getCurrentViewport: (to: THREE.Vector4) => to.copy(viewport),
    setSize: (w: number, h: number) => (size.set(w, h), viewport.set(0, 0, w, h)),
    getSize: (to: THREE.Vector2) => to.copy(size),
    ...{ getClearAlpha: () => 1, getClearColor() {}, setClearColor() {} },
    setRenderTarget: (to: THREE.WebGLRenderTarget | null) => (target = to),
    render(scene: THREE.Scene, camera: THREE.Camera) {
      if (!target) drawn(camera);
      else if (!scene.overrideMaterial)
        return; // worked out from what was drawn before
      else if (camera.layers.isEnabled(SHADE_LAYER)) cast();
      else shaded(target.viewport.z, target.viewport.w);
    },
  };
  return {
    canvas: canvas as unknown as HTMLCanvasElement & { clientWidth: number; clientHeight: number },
    renderer: renderer as unknown as THREE.WebGLRenderer,
    card,
  };
}

/** Storage, the colour scheme and the page stubbed for each test of the file that calls this. */
export function stubBrowser() {
  beforeEach(() => {
    vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {} });
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} }));
    vi.stubGlobal("document", { documentElement: { dataset: {}, classList: { toggle: () => {} } } });
    vi.stubGlobal("navigator", { language: "en" }); // whatever the machine speaks
    vi.stubGlobal("location", { href: "http://localhost:8080/" });
    vi.stubGlobal("ResizeObserver", NoObserver);
  });
  afterEach(() => vi.unstubAllGlobals());
}

// A skeleton with the metadata's joint names, a clip that turns one bone, and a fake mesh for each layer.
function figure(meta: Meta, layers: { id: string; with?: string }[]): Model {
  const bones = meta.joints.map((j) => Object.assign(new THREE.Bone(), { name: j.name }));
  const scene = new THREE.Group();
  scene.add(...bones);
  const turn = new THREE.QuaternionKeyframeTrack(
    "spine_01.quaternion",
    [0, 2],
    [0, 0, 0, 1, ...new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 1).toArray()],
  );
  const own = new Set<string>(["body", ...meta.layers.map((l) => l.id)]);
  // The face hangs below the one contact vertex, which is 5 cm above the floor.
  const fake = (beside = false) => ({
    visible: true,
    layers: new THREE.Layers(),
    skeleton: { bones, update() {} },
    geometry: {
      userData: {},
      morphAttributes: {},
      index: new THREE.Uint16BufferAttribute([], 1), // no faces
      setIndex() {},
      attributes: {
        position: { count: 1 },
        uv: new THREE.Float32BufferAttribute([0, 0], 2),
        skinIndex: new THREE.Uint16BufferAttribute([0, 0, 0, 0], 4),
        skinWeight: new THREE.Float32BufferAttribute([1, 0, 0, 0], 4),
      },
    },
    getVertexPosition: (_: number, v: THREE.Vector3) => v.set(0, beside ? -0.02 : 0.05, 0),
    localToWorld: (v: THREE.Vector3) => v,
  });
  return {
    scene,
    layers: Object.fromEntries(
      layers.map(({ id, with: of = id }) => {
        const beside = !own.has(id);
        const meshes = { mesh: fake(beside), prepassMesh: fake(), veilMesh: fake() };
        return [id, { id, of, beside, visible: true, ...meshes, opaque: {}, cutout: {}, veil: {} }];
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
 * the GLBs. `hits`: what each model's picker finds; `picks`: which models were drawn at each pick. A lighter model that
 * joins later (`more.later`) is not among the parts.
 */
export function figureParts(
  meta: Meta,
  start: Variant = "full",
  setups = new Map<string, THREE.Group>(),
  more: Partial<FigureParts> = {},
) {
  const figures = {
    full: figure(meta, [...meta.layers, ...(meta.face?.layers ?? [])]),
    lite: figure(meta, [{ id: "body" }]),
  };
  const on = () => (["full", "lite"] as const).filter((v) => figures[v].scene.visible && figures[v].scene.parent); // on stage
  const hits: Record<Variant, number | null> = { full: null, lite: null };
  const picks: Variant[][] = [];
  const picker = (v: Variant): Picker => ({
    prepare: async () => {},
    sync: vi.fn(),
    cell: () => (picks.push(on()), hits[v]),
    cellSoon: async () => (picks.push(on()), hits[v]),
    count: (_, cameras) => cameras.map(() => 1), // as much from every side
  });
  const pickers = { full: picker("full"), lite: picker("lite") };
  const there = more.later?.lite ? { full: figures.full } : figures;
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette);
  const files = { full: "full.glb", lite: "lite.glb" };
  const parts: FigureParts = { meta, files, figures: there, setups, palette, veilPalette, pickers, start, ...more };
  return { parts, figures, on, hits, picks, pickers, palette, veilPalette };
}

// A view on a stage of `size` that records what it draws: for each pane, the camera and which figures were on (`watch`:
// those of another figure too).
export function viewer(
  meta: Meta,
  start: Variant = "full",
  setups = new Map<string, THREE.Group>(),
  more: {
    body?: Body;
    bodies?: Body[];
    openOther?: (body: BodyId) => Promise<FigureParts>;
    materials?: Materials;
    later?: FigureParts["later"];
    motion?: MotionFile;
    surface?: Surface;
    library?: Shelved[];
    size?: [width: number, height: number];
  } = {},
) {
  const { bodies, openOther, size = [800, 600], ...own } = more;
  const { parts, figures, on, hits, picks, pickers, palette, veilPalette } = figureParts(meta, start, setups, own);
  let others = (): Variant[] => [];
  const touched = { pane: 0, rays: [] as (number | undefined)[], picks, drawn: [] as Drawn[], shadows: 0 };
  let drawing = 0; // the pane drawn
  const { canvas, renderer, card } = blankCanvas(
    ...size,
    (camera) =>
      touched.drawn.push({
        ...{ pane: drawing, camera, position: camera.position.toArray() },
        ...{ figures: on(), others: others() },
      }),
    () => touched.shadows++,
  );
  const scene = new THREE.Scene();
  scene.add(...Object.values(parts.figures).map((f) => f!.scene), ...setups.values());
  const real = createView(canvas, scene, 1, renderer);
  const view: View = Object.assign(Object.create(real) as View, {
    render(each?: (pane: number) => void) {
      drawing = 0;
      real.render((pane) => ((drawing = pane), each?.(pane)));
    },
    paneAt: () => touched.pane,
    ray: (_x: number, _y: number, pane?: number) => {
      touched.rays.push(pane);
      return new THREE.Ray(new THREE.Vector3(0.9, 1.4, 5), new THREE.Vector3(0, 0, -1));
    },
  });
  const v = new Viewer({ ...parts, canvas, view, bodies, openOther });
  return {
    v,
    view,
    canvas,
    card, // whether the graphics card is still busy
    figures,
    on, // which models are drawn
    hits, // what each model's picker finds
    pickers,
    palette,
    veilPalette,
    touched,
    // a click in a pane, where the picker of the model drawn there finds `cell`
    click: (cell: number | null, pane = 0, twice = false) => {
      touched.pane = pane;
      hits[v.compare ? (["full", "lite"] as const)[pane] : v.figure.variant] = cell;
      v.click(0, 0, twice);
    },
    /** Record which models of another figure are on in each pane drawn. */
    watch: (on: () => Variant[]) => (others = on),
    /** Whether all of what the figure shows, over a whole clip too, is in the picture the view goes to. */
    whole: () => spanFor(v.figure.extent(), view.sight, view.lens()) <= view.sight.span,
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

/**
 * The viewer drawing its frames, `frame` by frame: each `ms` after the last. `still`: for someone who asks for less motion.
 */
export function running({ v }: { v: Viewer }, still = false) {
  let next: (now: number) => void = () => {};
  let now = performance.now();
  const listens = { addEventListener() {} };
  vi.stubGlobal("performance", { now: () => now }); // no time but that of the frames, however slow the machine is
  vi.stubGlobal("requestAnimationFrame", (run: (now: number) => void) => ((next = run), 1));
  vi.stubGlobal("cancelAnimationFrame", () => {});
  vi.stubGlobal("window", listens);
  vi.stubGlobal("document", { ...document, ...listens });
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: still && query.includes("reduced-motion"), ...listens }));
  v.start();
  return (ms = 20, times = 1) => {
    for (let i = 0; i < times; i++) next((now += ms));
  };
}

/** A state copied as text, as one rebuilt from it gives it: its camera is rounded there, and so the angles it looks by. */
export const rebuilt = (state: DebugState) => ({
  ...state,
  view: {
    ...state.view,
    azimuth: expect.closeTo(state.view.azimuth, 2),
    elevation: expect.closeTo(state.view.elevation, 2),
    height: expect.closeTo(state.view.height, 3),
  },
});

export const cellOf = (meta: Meta, id: string) => meta.structures.find((s) => s.id === id)!.cell;

// RGB of a cell at full shade (the last row), from a palette texture.
export function colour(meta: Meta, texture: THREE.DataTexture, cell: number) {
  const { width, rows, cellPixels } = meta.palette;
  const i = ((rows - 1) * width + cell * cellPixels) * 4;
  return [...(texture.image.data as Uint8Array).slice(i, i + 3)];
}

export const bone = (figure: Model, name: string) => figure.boneByName.get(name)!.quaternion;
