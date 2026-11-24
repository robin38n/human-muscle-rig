import * as THREE from "three";
import {
  ABOUT,
  type DebugState,
  type Mark,
  type SetupProps,
  type UseSource,
  formatState,
  poseSpec,
  tidyAngles,
} from "./debug";
import { FLOOR, type Held, type Skin, Holds, nearPlane, toTarget, turned } from "./engine/holds";
import type { Lang, Meta, Mode, Patch, Pose, Use, Variant, Vec3, ViewSpec } from "./engine/meta";
import * as model from "./engine/model";
import { type Pane } from "./engine/panes";
import { createPaletteTexture, paintPalette } from "./engine/palette";
import { type Picker, createPicker, surfaceAt } from "./engine/pick";
import { type Angles, Rig, fromRotations, toRotations } from "./engine/rig";
import { type Axis, type Place, moveAxis, moveBack } from "./engine/position";
import {
  type DofRef,
  type Handle,
  copyAngles,
  drag,
  gripOf,
  handlePoint,
  handles,
  restore,
  setGrip,
} from "./engine/solver";
import { type Role, type Roles, ROLES, roleColors } from "./engine/roles";
import { Stretch } from "./engine/stretch";
import { createView, type View } from "./engine/view";
import * as look from "./look";
import { paintedCells, patchPick, surfaceCells, toggleCells } from "./selection";

const MODES: Mode[] = ["normal", "xray", "isolate"];
/** The model of each pane of the comparison: the full one on the left (or on top), the lighter one beside it. */
const PANES: Variant[] = ["full", "lite"];

export const TABS = ["anatomy", "poses", "joints", "moves", "debug"] as const;
export type Tab = (typeof TABS)[number];

const LANG_KEY = "hmr.lang";
const XRAY_PICK_KEY = "hmr.xrayPick";

// The language chosen last time, else the browser's.
function startLang(): Lang {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved === "en" || saved === "de") return saved;
  } catch {
    // storage blocked
  }
  return navigator.language.toLowerCase().startsWith("de") ? "de" : "en";
}

// Whether clicks in X-ray select soft tissue, as chosen last time.
function startXrayPick(): boolean {
  try {
    return localStorage.getItem(XRAY_PICK_KEY) === "1";
  } catch {
    return false; // storage blocked
  }
}

export interface PoseRequest {
  clip?: string | null;
  time?: number | null;
  pose?: string | null;
}

/**
 * App state and the actions on it. The UI reads the state; actions apply to the figure at once,
 * so a `render()` right after an action shows it.
 */
export class Viewer {
  /** The model drawn: the full one, or the lighter one (`meta.variants.lite`), which has the solid view only. */
  variant = $state<Variant>("full");
  /** Both models side by side, in one pose and one view (the full one is `variant` then); the solid view only. */
  compare = $state(false);
  mode = $state<Mode>("normal");
  opacity = $state(0.22);
  /** In X-ray a click selects the frontmost structure, soft tissue included; off: only what is drawn solid. */
  xrayPick = $state(startXrayPick());
  highlight = $state.raw<ReadonlySet<number>>(new Set());
  /** Show the structures the pose stretches, in the stretched colour (engine/roles.ts). */
  stretchShown = $state(false);
  /** Cells the pose shown stretches, while `stretchShown`, each with how far beyond the threshold (0 to 1). */
  stretched = $state.raw<ReadonlyMap<number, number>>(new Map());
  /** Show the muscles the pose or clip uses, by role and intensity (`use` of the metadata, engine/roles.ts). */
  useShown = $state(false);
  /** The pose or clip whose muscles in use are shown: the one shown, or the one an own pose was taken over from. */
  useFrom = $state.raw<UseSource | null>(null);
  /** Roles set through `hmr.setRoles`: structure ids with their intensity, by role. */
  roles = $state.raw<Partial<Record<Role, Record<string, number>>>>({});
  layers = $state<Record<string, boolean>>({});
  lang = $state<Lang>(startLang());
  theme = $state<look.ThemeChoice>(look.startTheme());
  scene = $state<look.SceneOptions>(look.startScene());
  uiVisible = $state(true);
  tab = $state<Tab>("anatomy");

  clip = $state<string | null>(null);
  time = $state(0);
  playing = $state(false);
  speed = $state(1);
  loop = $state(true);
  pose = $state<string | null>(null);
  /** The equipment on stage: that of the clip or pose shown, and still there once the pose is taken over. */
  setup = $state<string | null>(null);

  /** Own pose (named angles), shown when neither a pose of the metadata nor a clip is. */
  angles = $state.raw<Angles | null>(null);
  rootTranslation = $state.raw<Vec3>([0, 0, 0]);
  /** What keeps the own pose in place (engine/holds.ts), pins where they hold; without, it stands on the floor. */
  holds = $state.raw<Held[] | null>(null);
  /** The own pose as it was when it was taken over; "Reset pose" returns to it. */
  base = $state.raw<{ angles: Angles; rootTranslation: Vec3; holds: Held[] | null } | null>(null);
  handle = $state<string | null>(null);
  /** A handle is being moved on the figure. */
  dragging = $state(false);

  marking = $state(false);
  marks = $state.raw<Mark[]>([]);

  /** Counts the frames drawn: the debug preview follows it, because the camera is not reactive. */
  drawn = $state(0);

  /**
   * Canvas positions of the handles and marks in each pane, and the panes, refreshed after every frame drawn
   * while they show.
   */
  screen = $state.raw<{
    panes: Pane[];
    handles: Record<string, [number, number]>[];
    marks: [number, number][][];
  }>({ panes: [], handles: [], marks: [] });

  readonly meta: Meta;
  readonly rig: Rig;
  readonly stretch: Stretch;
  readonly placer: Holds;
  readonly handles: Handle[];
  readonly canvas: HTMLCanvasElement;
  #files: Partial<Record<Variant, string>>;
  #figures: Partial<Record<Variant, model.Model>>;
  #figure: model.Model;
  #setups: Map<string, THREE.Group>;
  #view: View;
  #palette: THREE.DataTexture;
  #veilPalette: THREE.DataTexture;
  #surfaceOf: Map<number, number[]>;
  #pickers: Partial<Record<Variant, Picker>>;
  #structureOf: Map<number, string>;
  #patchOf: Map<number, Patch>;
  #cells: Map<string, number> | undefined;
  #drag: { handle: Handle; plane: THREE.Plane; pane: number } | null = null;
  #shows = false; // the last `screen` held handles or marks
  #skins = new Map<string, Skin>();

  /**
   * Load metadata and both models from `base`; ?glb=<file name> in the page URL picks another GLB from there for the
   * model it belongs to, and starts on that model.
   */
  static async load(canvas: HTMLCanvasElement, base: string): Promise<Viewer> {
    const res = await fetch(`${base}human-muscle-rig.json`);
    if (!res.ok) throw new Error(`metadata not found (${res.status})`);
    const meta: Meta = await res.json();
    const palette = createPaletteTexture(meta.palette);
    const veilPalette = createPaletteTexture(meta.palette); // x-ray veil: same colours, never cut out
    const lite = meta.variants?.lite;
    const files: Partial<Record<Variant, string>> = { full: meta.files.glbMeshopt, lite: lite?.files.glbMeshopt };
    let start: Variant = "full";
    const requested = new URLSearchParams(location.search).get("glb");
    if (requested && /^[\w.-]+\.glb$/.test(requested)) {
      start = lite && Object.values(lite.files).includes(requested) ? "lite" : "full";
      files[start] = requested;
    }
    const variants = (Object.keys(files) as Variant[]).filter((v) => files[v]);
    const [loaded, setups] = await Promise.all([
      Promise.all(variants.map((v) => model.loadModel(base + files[v], meta, palette, veilPalette, v))),
      model.loadSetups(base, meta),
    ]);
    const figures: Partial<Record<Variant, model.Model>> = Object.fromEntries(variants.map((v, i) => [v, loaded[i]]));
    const scene = new THREE.Scene();
    scene.add(...loaded.map((f) => f.scene), ...setups.values());
    const view = createView(canvas, scene);
    const pickers: Partial<Record<Variant, Picker>> = Object.fromEntries(
      variants.map((v, i) => [v, createPicker(view.renderer, scene, loaded[i], meta)]),
    );
    return new Viewer({ meta, files, canvas, figures, setups, view, palette, veilPalette, pickers, start });
  }

  constructor(parts: {
    meta: Meta;
    files: Partial<Record<Variant, string>>;
    canvas: HTMLCanvasElement;
    figures: Partial<Record<Variant, model.Model>>;
    setups: Map<string, THREE.Group>;
    view: View;
    palette: THREE.DataTexture;
    veilPalette: THREE.DataTexture;
    pickers: Partial<Record<Variant, Picker>>;
    start: Variant;
  }) {
    this.meta = parts.meta;
    this.canvas = parts.canvas;
    this.#files = parts.files;
    this.#figures = parts.figures;
    this.variant = parts.start;
    this.#figure = parts.figures[parts.start]!;
    this.#only(null);
    this.#setups = parts.setups;
    this.#view = parts.view;
    this.#view.setBounds(() => this.#bounds());
    this.#palette = parts.palette;
    this.#veilPalette = parts.veilPalette;
    this.#pickers = parts.pickers;
    this.rig = new Rig(this.meta);
    this.stretch = new Stretch(this.meta, this.rig);
    this.placer = new Holds(this.meta, this.rig, (anchor) => this.#skin(anchor));
    this.handles = handles(this.rig);
    this.#surfaceOf = surfaceCells(this.meta);
    this.#structureOf = new Map(this.meta.structures.map((s) => [s.cell, s.id]));
    this.#patchOf = new Map((this.meta.patches ?? []).map((p) => [p.cell, p]));
    this.layers = Object.fromEntries(this.meta.layers.map((l) => [l.id, true]));
    this.#applyLook();
    look.watchSystemTheme(() => this.#applyLook());
    this.setMode("normal");
    this.#applyPose(null, 0, this.meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
  }

  // ---- interface

  /** The GLB of the model drawn. */
  get file(): string {
    return this.#files[this.variant]!;
  }

  /** Whether the metadata and the files offer the lighter model. */
  get hasLite(): boolean {
    return !!this.#figures.lite;
  }

  /** What is drawn is, or includes, the lighter model: the solid view of one part, without modes and layers. */
  get solidOnly(): boolean {
    return this.variant === "lite" || this.compare;
  }

  /** The view modes of what is drawn; the lighter model has the solid view only (`meta.variants.lite.modes`). */
  get modes(): Mode[] {
    return this.solidOnly ? (this.meta.variants?.lite?.modes ?? ["normal"]) : MODES;
  }

  /** The models the structure lists have to cover: those drawn. */
  get shown(): Variant[] {
    return this.compare ? PANES : [this.variant];
  }

  /** Posing by hand belongs to the Joints tab: the handles show while it is open. */
  get editing() {
    return this.tab === "joints";
  }

  /** Whether the own pose differs from where it started. */
  get edited() {
    return (
      this.angles !== null && this.base !== null && (this.angles !== this.base.angles || this.holds !== this.base.holds)
    );
  }

  setTab(tab: Tab) {
    this.tab = tab;
    if (tab !== "joints") this.handle = null;
    else if (!this.angles) this.#takeOver();
    else this.base ??= { angles: this.angles, rootTranslation: this.rootTranslation, holds: this.holds };
    this.#view.state.dirty = true; // redraw, which places or removes the handles
  }

  setLang(lang: Lang) {
    this.lang = lang;
    try {
      localStorage.setItem(LANG_KEY, lang);
    } catch {
      // storage blocked: the choice lasts until the page is closed
    }
  }

  setXrayPick(on: boolean) {
    this.xrayPick = on;
    try {
      localStorage.setItem(XRAY_PICK_KEY, on ? "1" : "0");
    } catch {
      // storage blocked: the choice lasts until the page is closed
    }
  }

  /** Light, dark or as the system says; remembered. */
  setTheme(theme: look.ThemeChoice) {
    this.theme = theme;
    look.remember({ theme });
    this.#applyLook();
  }

  /** Floor and background of the stage; remembered. */
  setScene(options: Partial<look.SceneOptions>) {
    Object.assign(this.scene, options);
    look.remember(options);
    this.#applyLook();
  }

  // ---- display

  setMode(mode: Mode, opacity = this.opacity) {
    if (!MODES.includes(mode)) throw new Error(`unknown mode ${mode}`);
    if (!this.modes.includes(mode)) {
      throw new Error(`the ${this.compare ? "comparison" : `${this.variant} model`} has no ${mode} mode`);
    }
    this.mode = mode;
    this.opacity = opacity;
    for (const figure of Object.values(this.#figures)) model.setMode(figure, mode, opacity);
    this.#repaint();
  }

  /** Draw the full model or the lighter one, in the pose and with the highlight shown now; the lighter one is solid. */
  setVariant(variant: Variant) {
    this.#show(variant, false);
  }

  /** Both models side by side, the full one first, in the pose and the view shown now; off: the full model alone. */
  setCompare(on: boolean) {
    this.#show("full", on);
  }

  // One model, or both: the full one is the reference of the pose then (grounding, taking over, holds).
  // Entering the comparison backs the camera off when a half would cut the figure, unless the caller sets the camera.
  #show(variant: Variant, compare: boolean, keepCamera = false) {
    const figure = this.#figures[variant];
    if (!figure) throw new Error(`no ${variant} model`);
    if (compare && !this.#figures.lite) throw new Error("no lighter model to compare with");
    if (variant === this.variant && compare === this.compare) return;
    const entering = compare && !this.compare;
    this.variant = variant;
    this.compare = compare;
    this.#figure = figure;
    this.#only(null);
    this.#view.split(compare);
    this.#applyLayers();
    if (this.angles) this.#applyCustom(this.angles, this.rootTranslation);
    else this.#setPose(this.clip, this.time, this.pose ? this.meta.poses[this.pose] : null);
    if (!this.modes.includes(this.mode)) this.setMode("normal");
    else this.#repaint(); // the pickers follow the palette
    if (entering && !keepCamera) this.#view.fitBack();
  }

  setHighlight(cells: Iterable<number>) {
    this.highlight = new Set(cells);
    this.#repaint();
  }

  toggleHighlight(cells: number[]) {
    this.setHighlight(toggleCells(this.highlight, cells));
  }

  setStretchShown(on: boolean) {
    this.stretchShown = on;
    this.#restretch();
  }

  setUseShown(on: boolean) {
    this.useShown = on;
    this.#repaint();
  }

  /** The example data of `useFrom`; null where the metadata has none. */
  get use(): Use | null {
    const from = this.useFrom;
    if (!from) return null;
    const found = from.kind === "clip" ? this.meta.clips.find((c) => c.name === from.name) : this.meta.poses[from.name];
    return found?.use ?? null;
  }

  /**
   * Roles of the app's movement: structure ids by role, as a list (each at intensity 1) or each with its intensity
   * from 0 to 1. A structure with several shows the first of ROLES.
   */
  setRoles(roles: Partial<Record<Role, string[] | Record<string, number>>>) {
    const given = (r: Role) => {
      const ids = roles[r] ?? [];
      return Array.isArray(ids) ? Object.fromEntries(ids.map((id) => [id, 1])) : { ...ids };
    };
    this.roles = Object.fromEntries(ROLES.map((r) => [r, given(r)]).filter(([, ids]) => Object.keys(ids).length));
    this.#repaint();
  }

  /** Layers are the full model's; the lighter one is a single part. The comparison shows the full model whole. */
  setLayers(flags: Record<string, boolean>) {
    for (const [id, on] of Object.entries(flags)) if (id in this.layers) this.layers[id] = !!on;
    this.#applyLayers();
  }

  #applyLayers() {
    const all = Object.fromEntries(Object.keys(this.layers).map((id) => [id, true]));
    model.setLayerVisibility(this.#figures.full!, this.compare ? all : { ...this.layers });
    this.#view.state.dirty = true;
  }

  setUiVisible(on: boolean) {
    this.uiVisible = on;
    document.documentElement.classList.toggle("bare", !on); // the canvas takes the whole window
    // Without the interface the picture is the reference one, whatever was chosen; setState can change it.
    const { theme, ...scene } = on ? { theme: look.startTheme(), ...look.startScene() } : look.REFERENCE;
    this.theme = theme;
    Object.assign(this.scene, scene);
    this.#applyLook();
    this.#view.resize();
  }

  // What the comparison keeps whole: the figure as posed and the equipment of its setup.
  #bounds(): THREE.Box3 {
    const box = model.figureBox(this.#figure);
    const props = this.setup ? this.#setups.get(this.setup) : null;
    return props ? box.union(new THREE.Box3().setFromObject(props)) : box;
  }

  /** Look at the figure as it is posed now, from the starting direction. */
  resetView() {
    this.#view.reset(model.figureBox(this.#figure));
  }

  setView(spec: ViewSpec) {
    this.#view.setView(spec);
  }

  render() {
    // in the comparison each pane draws its own figure, from the one camera
    this.#view.render(this.compare ? (pane) => this.#only(PANES[pane]) : undefined);
    if (this.compare) this.#only(null);
    this.#place();
    this.drawn++;
  }

  // ---- poses and clips

  selectClip(clip: string | null) {
    this.playing = clip !== null;
    this.loop = this.meta.clips.find((c) => c.name === clip)?.loop ?? true;
    this.#applyPose(clip, 0);
  }

  /** Leave the clip for the pose the viewer starts in. */
  closeClip() {
    this.selectPose(this.meta.poses.stand ? "stand" : "rest");
  }

  selectPose(pose: string) {
    this.playing = false;
    this.#applyPose(null, 0, pose);
  }

  togglePlay() {
    if (!this.clip) return;
    const duration = this.#duration();
    if (!this.playing && !this.loop && this.time >= duration) this.time = 0; // replay from the start
    this.playing = !this.playing;
  }

  scrub(time: number) {
    this.playing = false;
    this.#applyPose(this.clip, time);
  }

  /** A clip at a time, a static pose by name, or the rest pose when neither is given. */
  setPose({ clip = null, time = 0, pose = null }: PoseRequest) {
    this.playing = false;
    this.#applyPose(clip, time ?? 0, pose);
  }

  // ---- posing by hand

  /** An own pose: named angles, standing on the floor unless `rootTranslation` says otherwise. */
  setAngles(angles: Angles, rootTranslation?: Vec3) {
    this.holds = null;
    this.#applyCustom(angles, rootTranslation ?? this.rootTranslation);
    if (!rootTranslation) this.ground();
    this.base = { angles, rootTranslation: this.rootTranslation, holds: null };
  }

  /** Back to the pose the editing started from, with its holds. */
  resetPose() {
    if (!this.base) return;
    this.holds = this.base.holds;
    this.#applyCustom(this.base.angles, this.base.rootTranslation);
  }

  /** Give up the holds and set the figure down on the floor. */
  letGo() {
    this.holds = null;
    this.ground();
  }

  setAngle(joint: string, dof: string, value: number) {
    const next = copyAngles(this.angles ?? {});
    (next[joint] ??= {})[dof] = value;
    this.#edit(next);
  }

  grip(handle: Handle): number {
    return gripOf(this.rig, this.angles ?? {}, handle.grip);
  }

  setGrip(handle: Handle, value: number) {
    this.#edit(setGrip(this.rig, this.angles ?? {}, handle.grip, value));
  }

  /** Rotations back to what they were when the editing started. */
  resetAngles(rotations: DofRef[]) {
    if (!this.angles || !this.base) return;
    this.#edit(restore(this.angles, this.base.angles, rotations));
    this.ground();
  }

  /**
   * Bring one axis of a handle's place (engine/position.ts) to `value` as far as its rotations allow, like a
   * drag on the figure. The other two axes aim at `from`. Not while the figure keeps its holds.
   */
  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    if (!this.angles || this.holds) return;
    this.#applyCustom(
      moveAxis(this.rig, this.angles, this.rootTranslation, handle, from, axis, value),
      this.rootTranslation,
    );
  }

  /** One axis of a handle's place back to where it was when the editing started. */
  resetPlace(handle: Handle, axis: Axis) {
    if (!this.angles || !this.base || this.holds) return;
    this.#applyCustom(
      moveBack(this.rig, this.angles, this.rootTranslation, handle, axis, this.base),
      this.rootTranslation,
    );
    this.ground();
  }

  /** Lower or raise the figure so that its lowest point rests on the floor; one that keeps its holds stays. */
  ground() {
    if (!this.angles || this.holds) return;
    const low = model.lowestPoint(this.#figure);
    const [x, y, z] = this.rootTranslation;
    this.#applyCustom(this.angles, [x, y - low, z]);
  }

  /** Take hold of a handle in a pane (the comparison has one set of handles in each). */
  beginDrag(id: string, pane = 0) {
    const handle = this.handles.find((h) => h.id === id);
    if (!handle || !this.angles) return;
    this.handle = id;
    if (!handle.drag.length) return; // this one only opens its rotations
    const world = this.rig.world(this.rig.solve(this.angles), this.rootTranslation);
    const point = handlePoint(this.rig, world, handle);
    const normal = this.#view.state.camera.getWorldDirection(new THREE.Vector3());
    this.#drag = { handle, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, point), pane };
    this.#view.controls.enabled = false;
  }

  dragTo(clientX: number, clientY: number) {
    if (!this.#drag || !this.angles) return;
    const target = this.#view
      .ray(clientX, clientY, this.#drag.pane)
      .intersectPlane(this.#drag.plane, new THREE.Vector3());
    if (!target) return;
    this.dragging = true;
    const ahead = this.holds && this.#lookAhead();
    const placed = ahead
      ? (angles: Angles) => {
          const { q, root } = this.#placed(angles, ahead, 4); // a look ahead: the edit places it fully
          return this.rig.world(q, root);
        }
      : undefined;
    this.#edit(drag(this.rig, this.angles, this.rootTranslation, this.#drag.handle, target, 16, placed));
  }

  endDrag() {
    if (!this.#drag) return;
    this.#drag = null;
    this.dragging = false;
    this.#view.controls.enabled = true;
    this.ground();
  }

  /** The own pose as an entry for rig/motion.yaml. */
  poseText(name = "my_pose"): string {
    const kept = this.angles &&
      this.holds?.length && {
        setup: this.setup,
        hold: this.placer.describe(this.holds),
        props: (this.setup && (this.meta.setups[this.setup] as { props?: SetupProps }).props) || [],
      };
    return poseSpec(name, this.angles ?? this.#currentAngles(), kept || undefined);
  }

  // ---- the figure under the pointer

  /**
   * A click on the figure: select the structure, or mark the point while the Debug tab is marking. In the
   * comparison the pane clicked in says which model is asked; what is selected counts in both.
   */
  click(clientX: number, clientY: number) {
    const pane = this.#view.paneAt(clientX, clientY);
    const variant = this.compare ? PANES[pane] : this.variant;
    const figure = this.#figures[variant]!;
    if (this.marking && this.tab === "debug") {
      const alpha = this.#palette.image.data as Uint8Array;
      const hit = surfaceAt(figure, this.meta, this.#view.ray(clientX, clientY, pane), alpha);
      if (hit) {
        const { cell, layer, point, vertex } = hit;
        const rest = model.restPosition(figure, layer, vertex);
        this.marks = [...this.marks, { structure: this.#cellName(cell), layer, point, vertex, rest }];
        this.#view.state.dirty = true;
      }
      return;
    }
    const { x, y, width, height } = this.#view.pixel(clientX, clientY, pane);
    const through = this.mode === "xray" && this.xrayPick;
    if (this.compare) this.#only(variant); // the picker draws the scene: only the figure it asks about
    let cell: number | null;
    try {
      cell = this.#pickers[variant]!.cell(this.#view.state.camera, x, y, width, height, through);
    } finally {
      if (this.compare) this.#only(null);
    }
    if (cell === null) return;
    const patch = this.#patchOf.get(cell);
    if (patch) this.toggleHighlight(patchPick(patch, this.#cellOf, this.highlight));
    else if (this.#structureOf.has(cell)) this.toggleHighlight([cell]);
  }

  removeMark(index: number) {
    this.marks = this.marks.filter((_, i) => i !== index);
    this.#view.state.dirty = true;
  }

  clearMarks() {
    this.marks = [];
    this.#view.state.dirty = true;
  }

  // ---- debug state

  state(): DebugState {
    const ids = this.meta.structures.filter((s) => this.highlight.has(s.cell)).map((s) => s.id);
    return {
      about: ABOUT,
      model: { name: this.meta.name, version: this.meta.version, file: this.file },
      variant: this.variant,
      compare: this.compare,
      viewport: [this.canvas.clientWidth, this.canvas.clientHeight],
      camera: this.#view.camera(),
      view: this.#view.shotView(),
      mode: this.mode,
      opacity: this.opacity,
      theme: look.resolveTheme(this.theme),
      scene: { ...this.scene },
      layers: { ...this.layers },
      highlight: ids,
      stretched: this.stretchShown,
      use: this.useShown,
      roles: this.roles,
      pose: this.pose,
      clip: this.clip ? { name: this.clip, time: this.time } : null,
      setup: this.setup,
      ...(this.angles && this.holds?.length && { hold: this.placer.describe(this.holds) }),
      ...(this.angles && { useFrom: this.useFrom }),
      angles: tidyAngles(this.angles ?? this.#currentAngles()),
      rootTranslation: this.angles ? this.rootTranslation : model.currentPose(this.#figure).rootTranslation,
      marks: this.marks,
    };
  }

  stateText(): string {
    return formatState(this.state());
  }

  /** Rebuild a state copied from the debug tab; missing parts stay as they are. */
  setState(s: Partial<DebugState>) {
    if (s.compare && this.hasLite)
      this.#show("full", true, !!s.camera); // the camera it records is set below
    else if (s.variant && this.#figures[s.variant]) this.setVariant(s.variant);
    else if (s.compare === false && this.compare) this.setCompare(false);
    if (s.layers) this.setLayers(s.layers);
    if (s.mode && this.modes.includes(s.mode)) this.setMode(s.mode, s.opacity ?? this.opacity);
    if (s.highlight) {
      const cellOf = new Map(this.meta.structures.map((x) => [x.id, x.cell]));
      this.setHighlight(s.highlight.map((id) => cellOf.get(id)).filter((c) => c !== undefined));
    }
    if (s.roles) this.setRoles(s.roles);
    if (s.stretched !== undefined) this.stretchShown = s.stretched;
    if (s.use !== undefined) this.useShown = s.use;
    if (s.clip) this.setPose({ clip: s.clip.name, time: s.clip.time });
    else if (s.pose) this.setPose({ pose: s.pose });
    else if (s.angles) {
      this.useFrom = s.useFrom ?? null; // the pose or clip the own pose was taken over from
      const held = s.hold ? (this.placer.targets(s.hold).filter((h) => h.target !== "pin") as Held[]) : [];
      this.holds = held.length ? held : null;
      this.#applyCustom(s.angles, s.rootTranslation ?? [0, 0, 0]);
      this.base = { angles: s.angles, rootTranslation: this.rootTranslation, holds: this.holds };
      if (s.setup !== undefined) this.#showSetup(s.setup); // an own pose keeps the equipment it was made on
    }
    if (s.camera) this.#view.setCamera(s.camera);
    const { theme, ...scene } = look.stateLook(s); // shown, not remembered
    if (theme) this.theme = theme;
    Object.assign(this.scene, scene);
    this.#applyLook();
    if (s.marks) this.marks = s.marks;
    this.#restretch();
    this.#repaint();
    this.#view.state.dirty = true;
  }

  // ---- checks

  skinnedPositions(layer: string, indices?: number[] | null) {
    return model.skinnedPositions(this.#figure, layer, indices);
  }

  /** Frame loop: advances a playing clip, draws when something changed, then places handles and marks. */
  start() {
    let last = performance.now();
    const frame = (now: number) => {
      const dt = ((now - last) / 1000) * this.speed;
      last = now;
      if (this.playing && this.clip) {
        const duration = this.#duration();
        let t = this.time + dt;
        if (t >= duration) {
          if (this.loop) t %= duration;
          else [t, this.playing] = [duration, false];
        }
        this.#applyPose(this.clip, t);
      }
      if (this.#view.state.dirty) this.render();
      requestAnimationFrame(frame);
    };
    frame(last);
    this.#listen();
  }

  // ---- internals

  // The pose goes to every figure drawn: in the comparison both.
  #setPose(clip: string | null, time: number, pose: Pose | null) {
    for (const v of this.shown) model.setPose(this.#figures[v]!, clip, time, pose);
  }

  // Draw one figure only, or (null) those that are on.
  #only(variant: Variant | null) {
    for (const [v, f] of Object.entries(this.#figures)) {
      f.scene.visible = variant === null ? this.compare || v === this.variant : v === variant;
    }
  }

  #duration() {
    return this.#figure.clips.get(this.clip!)!.duration;
  }

  #applyPose(clip: string | null, time: number, pose: string | null = null) {
    if (pose && !this.meta.poses[pose]) throw new Error(`unknown pose ${pose}`);
    this.clip = clip;
    this.time = time;
    this.pose = clip ? null : pose;
    this.angles = null;
    this.holds = null;
    this.#setPose(clip, time, this.pose ? this.meta.poses[this.pose] : null);
    this.#showSetup(
      (clip ? this.meta.clips.find((c) => c.name === clip)?.setup : this.pose && this.meta.poses[this.pose].setup) ??
        null,
    );
    this.#view.state.dirty = true;
    this.#restretch();
    this.#showUse(clip ? { kind: "clip", name: clip } : this.pose ? { kind: "pose", name: this.pose } : null);
    if (this.editing) this.#takeOver(); // the Joints tab only ever shows an own pose
  }

  #showSetup(name: string | null) {
    if (name && !this.#setups.has(name)) throw new Error(`unknown setup ${name}`);
    this.setup = name;
    model.showSetup(this.#setups, name);
  }

  #applyCustom(angles: Angles, rootTranslation: Vec3) {
    const rotations = toRotations(this.rig, this.rig.solve(angles));
    this.clip = null;
    this.pose = null;
    this.playing = false;
    this.angles = angles;
    this.rootTranslation = rootTranslation;
    this.#setPose(null, 0, { rotations, rootTranslation });
    this.#view.state.dirty = true;
    this.#restretch();
  }

  // An edit of the own pose: placed by its holds, else with the root where it is (set down on the floor after).
  #edit(angles: Angles) {
    if (!this.holds) return this.#applyCustom(angles, this.rootTranslation);
    const { q, turn, root } = this.#placed(angles);
    // the turn goes into the root's angles, so that they describe what is shown
    const root0 = this.rig.joints[0].name;
    this.#applyCustom(turn ? { ...angles, [root0]: this.rig.decompose(0, q[0]) } : angles, root);
  }

  // Local rotations and root translation where the holds put the figure for these angles; whether it turned.
  #placed(angles: Angles, placer = this.placer, steps?: number) {
    const solved = this.rig.solve(angles);
    const { turn, root } = placer.placement(solved, this.holds!, { near: this.rootTranslation, steps });
    const q = turned(solved, turn);
    return { q, root, turn: q !== solved };
  }

  // A drag tries many poses: a placer that scans only the surface lying within 3 cm of its plane now.
  #lookAhead(): Holds {
    const world = this.rig.world(this.rig.solve(this.angles!), this.rootTranslation);
    const near = new Map<string, Skin>();
    for (const { anchor, target } of this.holds!) {
      if (target.kind !== "plane" || (anchor.joint !== null && !anchor.within)) continue;
      near.set(anchor.name, nearPlane(this.#skin(anchor.name), this.rig, world, target.direction!, 0.03));
    }
    return new Holds(this.meta, this.rig, (anchor) => near.get(anchor) ?? this.#skin(anchor));
  }

  // The surface points an anchor rests with (engine/holds.ts `Surface`), from the figure in the rest pose; read once.
  #skin(anchor: string): Skin {
    const key = `${this.variant}/${anchor}`;
    const known = this.#skins.get(key);
    if (known) return known;
    const spec = anchor === FLOOR ? null : this.placer.anchors.get(anchor)!;
    const region = new Set(spec?.region);
    const near = spec?.within ? spec.offset.clone().add(this.rig.joints[spec.joint!].position) : null;
    const skin = { positions: [] as number[], joints: [] as number[], weights: [] as number[] };
    const shown = model.currentPose(this.#figure);
    model.setPose(this.#figure, null, 0, null);
    for (const [id, { mesh }] of Object.entries(this.#figure.layers)) {
      const bones = mesh.skeleton.bones.map((b) => this.rig.index.get(b.name)!);
      const { skinIndex, skinWeight } = mesh.geometry.attributes;
      model.skinnedPositions(this.#figure, id).forEach((p, i) => {
        const joints = [0, 1, 2, 3].map((k) => bones[skinIndex.getComponent(i, k)]);
        const weights = [0, 1, 2, 3].map((k) => skinWeight.getComponent(i, k));
        if (spec && weights.reduce((s, w, k) => s + (region.has(joints[k]) ? w : 0), 0) <= 0.5) return;
        if (near && near.distanceTo(new THREE.Vector3(...p)) >= spec!.within) return;
        skin.positions.push(...p);
        skin.joints.push(...joints);
        skin.weights.push(...weights);
      });
    }
    model.setPose(this.#figure, null, 0, shown);
    this.#skins.set(key, skin);
    return skin;
  }

  // Named angles of whatever is shown; the figure does not move.
  #currentAngles(): Angles {
    return this.rig.anglesOf(fromRotations(this.rig, model.currentPose(this.#figure).rotations));
  }

  // Continue from what is shown as an own pose, with its holds.
  #takeOver() {
    const shown = model.currentPose(this.#figure);
    const angles = tidyAngles(this.#currentAngles());
    const holds = this.#heldNow(shown);
    this.#applyCustom(angles, shown.rootTranslation);
    this.holds = holds;
    this.base = { angles, rootTranslation: shown.rootTranslation, holds };
  }

  // The holds of the pose or clip frame shown, pins at the places their anchors have in it; null without.
  #heldNow(shown: Pose): Held[] | null {
    const hold = this.clip
      ? this.meta.clips
          .find((c) => c.name === this.clip)
          ?.holds?.filter((h) => h.time <= this.time + 1e-6)
          .at(-1)?.hold
      : this.pose && this.meta.poses[this.pose].hold;
    if (!hold) return null;
    const world = this.rig.world(fromRotations(this.rig, shown.rotations), shown.rootTranslation);
    return this.placer.targets(hold).map(({ anchor, target }) => ({
      anchor,
      target: target === "pin" ? toTarget("point", this.placer.at(anchor, world)) : target,
    }));
  }

  // The cell of every structure by id.
  get #cellOf(): Map<string, number> {
    return (this.#cells ??= new Map(this.meta.structures.map((x) => [x.id, x.cell])));
  }

  // A structure by its cell; a patch cell by what it covers and what shows through.
  #cellName(cell: number): string {
    const patch = this.#patchOf.get(cell);
    if (patch) return `patch ${cell}: ${patch.covering} over ${patch.deep.join(", ")}`;
    return this.#structureOf.get(cell) ?? `cell ${cell}`;
  }

  // The theme on the page and on the stage, and the scene options.
  #applyLook() {
    const theme = look.resolveTheme(this.theme);
    document.documentElement.dataset.theme = theme;
    this.#view.setLook({ theme, ...this.scene });
  }

  // The stretched structures of what is shown; repaints only when they change by more than a colour step.
  #restretch() {
    const cells = this.stretchShown
      ? this.stretch.stretchedCells(fromRotations(this.rig, model.currentPose(this.#figure).rotations))
      : new Map<number, number>();
    const same = (c: number, t: number) => Math.abs((this.stretched.get(c) ?? -1) - t) < 0.004;
    if (cells.size === this.stretched.size && [...cells].every(([c, t]) => same(c, t))) return;
    this.stretched = cells;
    this.#repaint();
  }

  // The muscles in use of a pose or clip; repaints only when it is another one and they are shown.
  #showUse(from: UseSource | null) {
    if (from?.kind === this.useFrom?.kind && from?.name === this.useFrom?.name) return;
    this.useFrom = from;
    if (this.useShown) this.#repaint();
  }

  #repaint() {
    const highlight = paintedCells(this.highlight, this.mode, this.#surfaceOf);
    const cellOf = this.#cellOf;
    const use = this.useShown ? this.use : null;
    const roles: Roles = Object.fromEntries(
      ROLES.map((role) => {
        const cells = new Map<number, number>();
        // a covered muscle lights its cover too, at the highest intensity among those beneath it
        const add = (cell: number | undefined, t: number) => {
          if (cell === undefined) return;
          for (const c of paintedCells(new Set([cell]), this.mode, this.#surfaceOf)) {
            cells.set(c, Math.max(t, cells.get(c) ?? 0));
          }
        };
        for (const [id, t] of Object.entries(this.roles[role] ?? {})) add(cellOf.get(id), t);
        if (role === "stretched") for (const [c, t] of this.stretched) add(c, t);
        else for (const [id, t] of Object.entries(use?.[role] ?? {})) add(cellOf.get(id), t);
        return [role, cells];
      }),
    );
    const colored = roleColors(roles);
    const solidOnly = this.mode !== "normal";
    paintPalette(this.#palette, this.meta, { highlight, colored, roles, solidOnly });
    paintPalette(this.#veilPalette, this.meta, { highlight, colored, roles, copyPatches: solidOnly });
    for (const v of this.shown) this.#pickers[v]!.sync(this.#palette); // the hidden model has no pick
    this.#view.state.dirty = true;
  }

  // The handles and marks as each pane draws them: the same points through the one camera.
  #place() {
    const panes = this.#view.panes();
    const handles = panes.map(() => ({}) as Record<string, [number, number]>);
    const points: THREE.Vector3[] = [];
    if (this.editing && this.angles && this.uiVisible) {
      const world = this.rig.world(this.rig.solve(this.angles), this.rootTranslation);
      points.push(...this.handles.map((h) => handlePoint(this.rig, world, h)));
      panes.forEach((_, k) => this.#view.project(points, k).forEach((p, i) => (handles[k][this.handles[i].id] = p)));
    }
    const at = this.uiVisible ? this.marks.map((m) => new THREE.Vector3(...m.point)) : [];
    const marks = panes.map((_, k) => (at.length ? this.#view.project(at, k) : []));
    const shows = points.length > 0 || at.length > 0;
    if (shows || this.#shows || this.compare || this.screen.panes.length > 1) {
      this.screen = { panes, handles, marks };
    }
    this.#shows = shows;
  }

  // A click is a press and release in place; anything longer turns the camera.
  #listen() {
    let down: { x: number; y: number } | null = null;
    this.canvas.addEventListener("pointerdown", (e) => (down = e.button === 0 ? { x: e.clientX, y: e.clientY } : null));
    this.canvas.addEventListener("pointerup", (e) => {
      if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) this.click(e.clientX, e.clientY);
      down = null;
    });
  }
}
