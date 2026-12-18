import * as THREE from "three";
import { type Body, type BodyId, bodiesIn, changeBody, startBody } from "./bodies";
import { type DebugState, type Mark, type UseSource, nameOf, poseSpec } from "./debug";
import type { Held, Holds } from "./engine/holds";
import { FPS, type Played } from "./engine/keys";
import type { LetGoRefused, Making } from "./engine/making";
import type { Clip, Lang, Meta, Mode, MotionFile, Pose, Use, Variant, Vec3, ViewSpec } from "./engine/meta";
import * as model from "./engine/model";
import type { Opened } from "./engine/motionfile";
import {
  type CameraAction,
  PAN_STEP,
  PRESETS,
  type ScrollUse,
  type ViewNote,
  cellsBox,
  noteOf,
} from "./engine/navigate";
import { type Pane } from "./engine/panes";
import { createPaletteTexture } from "./engine/palette";
import { type Picker, createPicker, surfaceAt } from "./engine/pick";
import type { Angles, Rig } from "./engine/rig";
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
import { type Role, ROLES } from "./engine/roles";
import { wireStage } from "./engine/stage";
import type { Stretch } from "./engine/stretch";
import { type CameraState, createView, type View } from "./engine/view";
import * as look from "./look";
import { patchPick, toggleCells } from "./selection";
import { DebugStates } from "./state/debug";
import type { Origin, Shelf } from "./state/files";
import { ClipMaker } from "./state/making.svelte";
import { FILE, LIBRARY } from "./state/names";
import type { Side } from "./state/side";
import { OtherBody, shownBy } from "./state/other.svelte";
import { Figure, type FigureParts, PANES } from "./state/figure.svelte";
import type { OwnPose } from "./state/own.svelte";
import { History, type Snapshot } from "./state/undo";

export type { Origin, Shelf };

const MODES: Mode[] = ["normal", "xray", "isolate"];

export const TABS = ["anatomy", "poses", "moves", "joints", "debug"] as const;
export type Tab = (typeof TABS)[number];

const LANG_KEY = "hmr.lang";
const XRAY_PICK_KEY = "hmr.xrayPick";
const SCROLL_KEY = "hmr.scroll";
const TAB_KEY = "hmr.tab";
const STEP_PAUSE = 150; // ms without another step before a pose that takes long to place is placed (pickPose)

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

// The tab open last time, else Anatomy.
function startTab(): Tab {
  try {
    const saved = localStorage.getItem(TAB_KEY);
    return TABS.find((tab) => tab === saved) ?? "anatomy";
  } catch {
    return "anatomy"; // storage blocked
  }
}

// Whether clicks in X-ray select soft tissue, as chosen last time.
function startXrayPick(): boolean {
  try {
    return localStorage.getItem(XRAY_PICK_KEY) === "1";
  } catch {
    return false; // storage blocked
  }
}

// What a two-finger scroll on the stage does, as chosen last time: it turns the figure unless zoom was chosen.
function startScrollUse(): ScrollUse {
  try {
    return localStorage.getItem(SCROLL_KEY) === "zoom" ? "zoom" : "turn";
  } catch {
    return "turn"; // storage blocked
  }
}

export interface PoseRequest {
  clip?: string | null;
  time?: number | null;
  pose?: string | null;
}

/** The other body's viewer in the comparison of the sexes, and the canvas it draws on over its pane. */
export interface Partner {
  viewer: Viewer;
  canvas: HTMLCanvasElement;
}

/**
 * App state and the actions on it. The UI reads the state; actions apply to the figure at once,
 * so a `render()` right after an action shows it.
 */
export class Viewer {
  mode = $state<Mode>("normal");
  opacity = $state(0.22);
  /** In X-ray a click selects the frontmost structure, soft tissue included; off: only what is drawn solid. */
  xrayPick = $state(startXrayPick());
  /** What a two-finger scroll on the stage does; a mouse wheel's notch zooms either way (engine/navigate.ts). */
  scrollUse = $state<ScrollUse>(startScrollUse());
  /** The last change of view by a stage key or the View menu, for the stage's live region; `n` counts them. */
  viewNote = $state.raw<(ViewNote & { n: number }) | null>(null);
  highlight = $state.raw<ReadonlySet<number>>(new Set());
  /** Show the structures the pose stretches, in the stretched colour (engine/roles.ts). */
  stretchShown = $state(false);
  /** Show the muscles the pose or clip uses, by role and intensity (`use` of the metadata, engine/roles.ts). */
  useShown = $state(false);
  /** Roles set through `hmr.setRoles`: structure ids with their intensity, by role. */
  roles = $state.raw<Partial<Record<Role, Record<string, number>>>>({});
  layers = $state<Record<string, boolean>>({});
  lang = $state<Lang>(startLang());
  theme = $state<look.ThemeChoice>(look.startTheme());
  scene = $state<look.SceneOptions>(look.startScene());
  uiVisible = $state(true);
  tab = $state<Tab>("anatomy");
  playing = $state(false);
  speed = $state(1);
  loop = $state(true);
  /** A pose the keys stepped to that is placed once the stepping pauses (`pickPose`); null while none waits. */
  placing = $state<string | null>(null);
  handle = $state<string | null>(null);
  /** A handle is being moved on the figure. */
  dragging = $state(false);

  marking = $state(false);
  marks = $state.raw<Mark[]>([]);

  /** Counts the frames drawn: the debug preview follows it, because the camera is not reactive. */
  drawn = $state(0);

  /**
   * The comparison of the sexes: the other body beside this one, the male one first, each in the model drawn, in one
   * view (`setCompareBodies`). Not with the comparison of the models. `partnerLoading` while the other one loads,
   * `partnerLacks` while it cannot show what this one does (a pose or clip of the file open, the clip being made, or a
   * library file the other body has none of), and stands as the viewer starts instead.
   */
  compareBodies = $state(false);
  partnerLoading = $state(false);

  /**
   * Canvas positions of the handles and marks in each pane, and the panes, refreshed after every frame drawn
   * while they show.
   */
  screen = $state.raw<{
    panes: Pane[];
    handles: Record<string, [number, number]>[];
    marks: [number, number][][];
  }>({ panes: [], handles: [], marks: [] });
  /** This body's figure: what it shows and how (state/figure.svelte.ts). */
  readonly figure: Figure;
  readonly bodies: BodyId[];
  readonly handles: Handle[];
  readonly canvas: HTMLCanvasElement;
  #view: View;
  #drag: { handle: Handle; plane: THREE.Plane; pane: number } | null = null;
  #shows = false; // the clip being made on each figure
  #pick: ReturnType<typeof setTimeout> | undefined; // the examples' equipment, from its GLBs
  #history: History; // the library and the open file (state/files.ts)
  #maker: ClipMaker; // the clip being made (state/making.svelte.ts)
  #debug: DebugStates; // the debug state (state/debug.ts)
  #base: string; // the folders of the models and of the library (Viewer.load)
  #shelf: string;
  #loadPartner: (body: BodyId) => Promise<Partner>; // the other body's viewer for the comparison of the sexes
  #partner: Partner | null = null;
  #other = $state.raw<OtherBody | null>(null); // what the other body is handed (state/other.svelte.ts)
  #ticket = 0; // the comparison of the sexes entered last: one that is left while loading lets its viewer go
  #camera = ""; // the equipment an empty pane hid (#only)
  #frame = 0; // the frame loop's next request (start)
  #unwatch: () => void; // stops following the system's theme (dispose)

  /**
   * Load metadata and both models of a body from `base`; ?body=<id> in the page URL picks the body (bodies.ts), and
   * ?glb=<file name> another GLB from there for the model it belongs to, and starts on that model. `body` names the
   * body instead; `partner`: the other body's viewer in the comparison of the sexes, which another viewer drives.
   */
  static async load(
    canvas: HTMLCanvasElement,
    base: string,
    shelf = "./library/",
    { body: asked, partner = false }: { body?: BodyId; partner?: boolean } = {},
  ): Promise<Viewer> {
    const bodies = await bodiesIn(base);
    const body = asked ? bodies.find((b) => b.id === asked) : startBody(bodies, location.search);
    if (!body) throw new Error(`no ${asked} body is built`);
    const res = await fetch(base + body.metadata);
    if (!res.ok) throw new Error(`metadata not found (${res.status})`);
    const meta: Meta = await res.json();
    const palette = createPaletteTexture(meta.palette);
    const veilPalette = createPaletteTexture(meta.palette); // x-ray veil: same colours, never cut out
    const lite = meta.variants?.lite;
    const files: Partial<Record<Variant, string>> = { full: meta.files.glbMeshopt, lite: lite?.files.glbMeshopt };
    let start: Variant = "full";
    const requested = partner ? null : new URLSearchParams(location.search).get("glb"); // the page's body's
    if (requested && /^[\w.-]+\.glb$/.test(requested)) {
      start = lite && Object.values(lite.files).includes(requested) ? "lite" : "full";
      files[start] = requested;
    }
    const variants = (Object.keys(files) as Variant[]).filter((v) => files[v]);
    const examples = async (): Promise<MotionFile> => {
      const found = meta.files.motion && (await fetch(base + meta.files.motion));
      return found && found.ok ? found.json() : {};
    };
    // the library's files as text, each read when the viewer starts; none where there is no index
    const own = body.id === "male" ? shelf : `${shelf}${body.id}/`; // each body's in a folder of its own
    const library = async (): Promise<{ name: string; text: string }[]> => {
      try {
        const index = await fetch(`${own}index.json`);
        const { files: names } = (index.ok ? await index.json() : { files: [] }) as { files: string[] };
        return Promise.all(
          names.map(async (name) => ({ name, text: await (await fetch(own + encodeURIComponent(name))).text() })),
        );
      } catch {
        return [];
      }
    };
    const [loaded, setups, motion, shelved] = await Promise.all([
      Promise.all(variants.map((v) => model.loadModel(base + files[v], meta, palette, veilPalette, v))),
      model.loadSetups(base, meta),
      examples(),
      library(),
    ]);
    const figures: Partial<Record<Variant, model.Model>> = Object.fromEntries(variants.map((v, i) => [v, loaded[i]]));
    const scene = new THREE.Scene();
    scene.add(...loaded.map((f) => f.scene), ...setups.values());
    const view = createView(canvas, scene);
    const pickers: Partial<Record<Variant, Picker>> = Object.fromEntries(
      variants.map((v, i) => [v, createPicker(view.renderer, scene, loaded[i], meta)]),
    );
    return new Viewer({
      meta,
      body,
      bodies,
      files,
      canvas,
      figures,
      setups,
      view,
      palette,
      veilPalette,
      pickers,
      start,
      motion,
      library: shelved,
      base,
      shelf,
      partner,
    });
  }

  constructor(
    parts: FigureParts & {
      /** The bodies to choose from; without, the male one alone. */
      bodies?: Body[];
      canvas: HTMLCanvasElement;
      view: View;
      /** The folders of the models and of the library, for the other body's viewer. */
      base?: string;
      shelf?: string;
      /** This is the other body's viewer in the comparison of the sexes, which the one it is compared with drives. */
      partner?: boolean;
      /** The other body's viewer for the comparison of the sexes; without, it is loaded from `base` on a canvas of its own. */
      openPartner?: (body: BodyId) => Promise<Partner>;
    },
  ) {
    this.bodies = (parts.bodies ?? []).map((b) => b.id);
    this.canvas = parts.canvas;
    this.#base = parts.base ?? "./model/";
    this.#shelf = parts.shelf ?? "./library/";
    this.#loadPartner = parts.openPartner ?? ((body) => this.#openPartner(body));
    this.#view = parts.view;
    this.figure = new Figure(parts, {
      choices: this,
      redraw: () => (this.#view.state.dirty = true),
      making: () => this.#maker,
      onOwn: () => (this.playing = false),
      open: (opened) => this.#open(opened),
    });
    this.#view.setBounds(() => this.figure.bounds());
    this.handles = handles(this.rig);
    const side = this.#side();
    this.#history = new History({ snapshot: () => this.#snapshot(), restore: (s) => this.#restore(s) });
    this.#maker = new ClipMaker(this, side);
    this.#debug = new DebugStates(this, side);
    this.figure.setClips();
    this.layers = Object.fromEntries(this.meta.layers.map((l) => [l.id, true]));
    this.#applyLook();
    this.#unwatch = look.watchSystemTheme(() => this.#applyLook());
    this.setMode("normal");
    this.#applyPose(null, 0, this.meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
    document.documentElement.lang = this.lang;
    const tab = parts.partner ? this.tab : startTab(); // the Joints tab would take over the pose it is handed
    if (tab !== this.tab) this.setTab(tab);
  }

  // ---- this body's figure (state/figure.svelte.ts), as the interface reads it

  get meta(): Meta {
    return this.figure.meta;
  }

  get body(): BodyId {
    return this.figure.body;
  }

  get rig(): Rig {
    return this.figure.rig;
  }

  get stretch(): Stretch {
    return this.figure.stretch;
  }

  get placer(): Holds {
    return this.figure.placer;
  }

  get own(): OwnPose {
    return this.figure.own;
  }

  /** The model drawn: the full one, or the lighter one (`meta.variants.lite`), which has the solid view only. */
  get variant(): Variant {
    return this.figure.variant;
  }

  /** Both models side by side, in one pose and one view (the full one is `variant` then); the solid view only. */
  get compare(): boolean {
    return this.figure.compare;
  }

  get clip(): string | null {
    return this.figure.clip;
  }

  get time(): number {
    return this.figure.time;
  }

  get pose(): string | null {
    return this.figure.pose;
  }

  get setup(): string | null {
    return this.figure.setup;
  }

  get opened(): Opened | null {
    return this.figure.opened;
  }

  get loading() {
    return this.figure.loading;
  }

  get failed() {
    return this.figure.failed;
  }

  get useFrom(): UseSource | null {
    return this.figure.useFrom;
  }

  get stretched(): ReadonlyMap<number, number> {
    return this.figure.stretched;
  }

  get file(): string {
    return this.figure.file;
  }

  get hasLite(): boolean {
    return this.figure.hasLite;
  }

  get shown(): Variant[] {
    return this.figure.shown;
  }

  get use(): Use | null {
    return this.figure.use;
  }

  skinnedPositions(layer: string, indices?: number[] | null) {
    return this.figure.skinnedPositions(layer, indices);
  }

  // A clip at a time, else a pose, else the rest pose, each by key; the Joints tab only ever shows an own pose.
  #applyPose(clip: string | null, time: number, pose: string | null = null) {
    this.figure.applyPose(clip, time, pose);
    if (this.editing) this.figure.takeOver();
  }

  // The placing under way stopped, and a pose stepped to that waits.
  #drop() {
    clearTimeout(this.#pick);
    this.placing = null;
    this.figure.drop();
  }

  // `then` once the clip of `key` can play (Figure.whenPlaced); a pose stepped to that waits is dropped.
  #whenPlaced(key: string | null, then: () => void): Promise<void> {
    clearTimeout(this.#pick);
    this.placing = null;
    return this.figure.whenPlaced(key, then);
  }

  // A file opened, or none: on the figure, the clip being made played on top of it, and what is shown shown anew.
  #open(opened: Opened | null) {
    clearTimeout(this.#pick);
    this.placing = null;
    this.figure.open(opened);
    this.#maker.replay();
    this.#reshow();
  }

  // One model, or both: the full one is the reference of the pose then (grounding, taking over, holds).
  // Entering the comparison backs the camera off when a half would cut the figure, unless the caller sets the camera.
  #show(variant: Variant, compare: boolean, keepCamera = false) {
    if (!this.figure.models[variant]) throw new Error(`no ${variant} model`);
    if (compare && !this.figure.models.lite) throw new Error("no lighter model to compare with");
    if (compare && this.compareBodies) throw new Error("compare the two models or the two sexes, not both");
    if (variant === this.variant && compare === this.compare) return;
    const entering = compare && !this.compare;
    this.figure.show(variant, compare);
    this.#view.split(compare || this.compareBodies);
    if (!this.modes.includes(this.mode)) this.setMode("normal");
    else this.figure.repaint(); // the pickers follow the palette
    if (entering && !keepCamera) this.#view.fitBack();
  }

  #cellIn(variant: Variant, pane: number, clientX: number, clientY: number): number | null {
    const { x, y, width, height } = this.#view.pixel(clientX, clientY, pane);
    const through = this.mode === "xray" && this.xrayPick;
    return this.figure.cellIn(variant, this.#view.state.camera, x, y, width, height, through);
  }

  /** What is drawn is, or includes, the lighter model: the solid view of one part, without modes and layers. */
  get solidOnly(): boolean {
    return this.variant === "lite" || this.compare;
  }

  /** The view modes of what is drawn; the lighter model has the solid view only (`meta.variants.lite.modes`). */
  get modes(): Mode[] {
    return this.solidOnly ? (this.meta.variants?.lite?.modes ?? ["normal"]) : MODES;
  }

  // the motion files and the clip being made: state/files.ts and state/making.svelte.ts

  get library(): Shelf[] {
    return this.figure.motion.library;
  }

  get poses(): Record<string, Pose> {
    return this.figure.motion.poses;
  }

  get clips(): Record<string, Clip> {
    return this.figure.motion.clips;
  }

  get origins(): Origin[] {
    return this.figure.motion.origins;
  }

  get setupNames(): string[] {
    return this.figure.motion.setupNames;
  }

  get making(): Making | null {
    return this.#maker.making;
  }

  get made(): (Clip & { frames: Played }) | null {
    return this.#maker.made;
  }

  get madeProblem(): string {
    return this.#maker.madeProblem;
  }

  get key(): number | null {
    return this.#maker.key;
  }

  get madeKey(): string | null {
    return this.#maker.madeKey;
  }

  /** Posing by hand belongs to the Joints tab: the handles show while it is open. */
  get editing() {
    return this.tab === "joints";
  }

  // the own pose (state/own.svelte.ts)

  get angles(): Angles | null {
    return this.own.angles;
  }

  get rootTranslation(): Vec3 {
    return this.own.rootTranslation;
  }

  get holds(): Held[] | null {
    return this.own.holds;
  }

  get reach(): string[] {
    return this.own.reach;
  }

  get base() {
    return this.own.base;
  }

  /** Whether the own pose differs from where it started. */
  get edited() {
    return (
      this.angles !== null &&
      this.base !== null &&
      (this.angles !== this.base.angles || this.holds !== this.base.holds || this.reach !== this.base.reach)
    );
  }

  /** Open a tab; remembered. */
  setTab(tab: Tab) {
    this.tab = tab;
    try {
      localStorage.setItem(TAB_KEY, tab);
    } catch {
      // storage blocked: the tab is the first one at the next visit
    }
    if (tab !== "joints") this.handle = null;
    else if (!this.angles) this.figure.takeOver();
    this.#view.state.dirty = true; // redraw, which places or removes the handles
  }

  setLang(lang: Lang) {
    this.lang = lang;
    document.documentElement.lang = lang; // read with the language's rules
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

  /** Floor, background and centre of mass of the stage; remembered. */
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
    for (const figure of Object.values(this.figure.models)) model.setMode(figure, mode, opacity);
    this.figure.repaint();
  }

  /** Draw the full model or the lighter one, in the pose and with the highlight shown now; the lighter one is solid. */
  setVariant(variant: Variant) {
    this.#show(variant, false);
  }

  /** Another body, in the view and the pose shown now: the page loads its files anew. This one ends the comparison. */
  setBody(body: BodyId) {
    if (body === this.body) void this.setCompareBodies(false);
    else if (this.bodies.includes(body)) changeBody(body, this.state());
  }

  /**
   * The comparison of the sexes: the other body beside this one, the male one first, in the model drawn, in this pose
   * and view, which it follows after each frame drawn; off: this body alone. The other body's viewer draws over its pane on a
   * canvas of its own, which leaves the pointer to this one's. Resolves once the other body shows the view.
   */
  async setCompareBodies(on: boolean) {
    if (on === this.compareBodies) return;
    if (!on) return this.#leaveBodies();
    if (this.compare) throw new Error("compare the two models or the two sexes, not both");
    const other = this.bodies.find((b) => b !== this.body);
    if (!other) throw new Error("no other body is built");
    const ticket = ++this.#ticket;
    this.compareBodies = true;
    this.partnerLoading = true;
    this.#view.split(true);
    this.#view.fitBack();
    this.#view.state.dirty = true;
    let partner: Partner;
    try {
      partner = await this.#loadPartner(other);
    } catch (error) {
      if (ticket === this.#ticket) this.#leaveBodies();
      throw error;
    }
    if (ticket !== this.#ticket) {
      partner.viewer.dispose(); // left, or entered anew, while it loaded
      partner.canvas.remove();
      return;
    }
    this.#partner = partner;
    const beside = partner.viewer;
    this.#other = new OtherBody(this, {
      has: (view) => beside.figure.has(view),
      startPose: beside.figure.startPose,
      show: (view) => beside.takeView(view),
      setCamera: (camera) => beside.setCamera(camera),
      follow: (clip, time) => beside.follow(clip, time),
    });
    beside.start({ listen: false });
    this.#follow(partner);
    await this.#other.shown;
    this.partnerLoading = false;
    this.#view.state.dirty = true;
  }

  /** The other body in the comparison of the sexes, as it follows this one; null without. */
  get other(): OtherBody | null {
    return this.#other;
  }

  /** While the other body cannot show what this one does, and stands as it starts instead. */
  get partnerLacks(): boolean {
    return this.#other?.lacks ?? false;
  }

  /** The pane this body draws in the comparison of the sexes: the male one first. */
  get ownPane(): number {
    return this.body === "male" ? 0 : 1;
  }

  /** Both models side by side, the full one first, in the pose and the view shown now; off: the full model alone. */
  setCompare(on: boolean) {
    this.#show("full", on);
  }

  /** The cell under a point of the page on the figure drawn, as a click there picks it. */
  cellAt(clientX: number, clientY: number): number | null {
    return this.#cellIn(this.variant, 0, clientX, clientY);
  }

  /** The clip shown at the time of another viewer that shows the clip of that name (the comparison of the sexes). */
  follow(clip: string | null, time: number) {
    if (!clip || !this.clip || nameOf(clip) !== nameOf(this.clip) || this.time === time) return;
    this.scrub(time);
  }

  /** The camera of another viewer, as the comparison of the sexes shares it. */
  setCamera(camera: CameraState) {
    const taken = JSON.stringify(camera);
    if (taken === this.#camera) return;
    this.#camera = taken;
    this.#view.setCamera(camera);
    this.#view.state.dirty = true;
  }

  /** Stops drawing and lets the GPU go: the other body's viewer as the comparison ends. */
  dispose() {
    cancelAnimationFrame(this.#frame);
    this.#unwatch();
    this.#view.dispose();
  }

  setHighlight(cells: Iterable<number>) {
    this.highlight = new Set(cells);
    this.figure.repaint();
  }

  toggleHighlight(cells: number[]) {
    this.setHighlight(toggleCells(this.highlight, cells));
  }

  setStretchShown(on: boolean) {
    this.stretchShown = on;
    this.figure.restretch();
  }

  setUseShown(on: boolean) {
    this.useShown = on;
    this.figure.repaint();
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
    this.figure.repaint();
  }

  /** Layers are the full model's; the lighter one is a single part. The comparison shows the full model whole. */
  setLayers(flags: Record<string, boolean>) {
    for (const [id, on] of Object.entries(flags)) if (id in this.layers) this.layers[id] = !!on;
    this.figure.applyLayers();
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

  /** Look at the figure as it is posed now, from the starting direction. */
  resetView() {
    this.#view.reset(model.figureBox(this.figure.model));
  }

  setView(spec: ViewSpec) {
    this.#view.setView(spec);
  }

  setScrollUse(use: ScrollUse) {
    this.scrollUse = use;
    try {
      localStorage.setItem(SCROLL_KEY, use);
    } catch {
      // storage blocked
    }
  }

  /**
   * Move the camera (stage keys, View menu, wheel). Presets fit the figure as posed, framing the highlighted part
   * or else the figure; a zoom stays by the figure. With `say` the live region tells where the view ends.
   */
  navigate(action: CameraAction, say = true) {
    const view = this.#view;
    const figure = () => model.figureBox(this.figure.model);
    let part = false;
    switch (action.kind) {
      case "orbit":
        view.orbit(action.left, action.up);
        break;
      case "pan": {
        // a key's step: a share of the figure, at most of the height in view, so that a close-up keeps its place
        const size = figure().getSize(new THREE.Vector3());
        const shown = view.perPixel() * view.panes()[0].height;
        const step =
          action.unit === "pixel" ? view.perPixel() : PAN_STEP * Math.min(Math.max(size.x, size.y, size.z), shown);
        view.pan(action.right * step, action.up * step);
        break;
      }
      case "zoom":
        view.zoom(action.factor, action.at, this.figure.bounds());
        break;
      case "preset":
        view.look(PRESETS[action.preset], figure());
        break;
      case "reset":
        this.resetView();
        break;
      case "frame": {
        const cells = new Set([...this.highlight].flatMap((c) => [c, ...(this.figure.surfaceOf.get(c) ?? [])]));
        const box = cellsBox(this.figure.model, cells, this.meta.palette.cells);
        part = !box.isEmpty();
        view.frame(part ? box : figure());
        break;
      }
    }
    if (say) this.viewNote = { ...noteOf(action, view.shotView(), part), n: (this.viewNote?.n ?? 0) + 1 };
  }

  render() {
    this.figure.placeEquipment();
    this.figure.placeGuides();
    // each pane draws its own figure, from the one camera: in the comparison of the models its model; in that of the
    // sexes this body's pane its figure and the other body's pane nothing, which the other body's viewer covers
    const own = this.ownPane;
    if (this.compare) this.#view.render((pane) => this.figure.only(PANES[pane]));
    else if (this.compareBodies) this.#view.render((pane) => this.figure.only(pane === own ? this.variant : "none"));
    else this.#view.render();
    if (this.compare || this.compareBodies) this.figure.only(null);
    this.#place();
    if (this.#partner) this.#follow(this.#partner);
    this.drawn++;
  }

  // ---- poses and clips

  /** Play a clip, by key, from its start; one of the library or the open file first has its frames placed (`loading`). */
  selectClip(clip: string | null): Promise<void> {
    return this.#whenPlaced(clip, () => {
      this.playing = clip !== null;
      this.loop = (clip === null ? undefined : this.clips[clip]?.loop) ?? true;
      this.#applyPose(clip, 0);
    });
  }

  /** Leave the clip for the pose the viewer starts in. */
  closeClip() {
    this.selectPose(this.meta.poses.stand ? "stand" : "rest");
  }

  /** Show a pose by key; one of the library or the open file that cannot be placed stays out and is named in `failed`. */
  selectPose(pose: string) {
    this.#drop();
    this.playing = false;
    if (!this.figure.placeable(pose)) return;
    if (this.editing && this.angles) this.#history.record(); // the own pose it takes the place of comes back with undo
    this.figure.seen.add(pose);
    this.#applyPose(null, 0, pose);
  }

  /**
   * Show a pose the keys step to: at once where it is quick, an example or one placed before; one of the library or
   * the open file shown for the first time once the stepping pauses (`placing` names it meanwhile), so that holding a
   * key places only the pose it stops at. Any other pick drops it.
   */
  pickPose(pose: string) {
    const slow = (pose.startsWith(FILE) || pose.startsWith(LIBRARY)) && !this.figure.seen.has(pose);
    if (!slow) return this.selectPose(pose);
    this.#drop();
    this.placing = pose;
    this.#pick = setTimeout(() => this.selectPose(pose), STEP_PAUSE);
  }

  /** An own pose to edit, started from a pose of the examples, the library or the open file, with its holds. */
  startFrom(pose: string) {
    this.selectPose(pose); // taken over at once where the Joints tab is open
    if (!this.angles && this.pose === pose) this.figure.takeOver();
  }

  /** Stop placing the frames of a clip; what is shown stays. */
  cancelLoad() {
    this.#drop();
  }

  togglePlay() {
    if (!this.clip) return;
    const duration = this.figure.duration();
    if (!this.playing && !this.loop && this.time >= duration) this.figure.time = 0; // replay from the start
    this.playing = !this.playing;
  }

  scrub(time: number) {
    this.playing = false;
    this.#applyPose(this.clip, time);
  }

  /** One frame of the clip back (-1) or on (1), from the frame shown; paused. */
  stepFrame(by: -1 | 1) {
    if (!this.clip) return;
    const last = Math.floor(this.figure.duration() * FPS + 1e-6);
    this.scrub(Math.min(last, Math.max(0, Math.round(this.time * FPS) + by)) / FPS);
  }

  /**
   * A clip at a time, a static pose, or the rest pose when neither is given; each by key, or by name as a state names
   * it. Resolves once shown: a clip of the library or the open file first has its frames placed (`loading`).
   */
  setPose({ clip = null, time = 0, pose = null }: PoseRequest): Promise<void> {
    this.playing = false;
    const key = clip && this.figure.motion.keyOf("clip", clip);
    return this.#whenPlaced(key, () => this.#applyPose(key, time ?? 0, pose && this.figure.motion.keyOf("pose", pose)));
  }

  // ---- posing by hand

  /** An own pose: named angles, standing on the floor unless `rootTranslation` says otherwise. */
  setAngles(angles: Angles, rootTranslation?: Vec3) {
    this.own.start(angles, rootTranslation ?? this.rootTranslation, { place: !rootTranslation });
  }

  /** Back to the pose the editing started from, with its holds. */
  resetPose() {
    if (!this.base) return;
    this.#history.record();
    this.own.reset();
  }

  /** Give up the holds and set the figure down on the floor. */
  letGo() {
    this.#history.record();
    this.own.hold(null);
  }

  /**
   * What an anchor of the own pose is held on: `floor`, `pin` (where it is now), a prop of the setup on stage by its
   * id (along a cylinder, or on the face of a box nearest the anchor), or nothing. The figure is placed anew by its
   * holds at once; letting the last one go sets it down on the floor.
   */
  setHold(name: string, on: string | null) {
    if (!this.angles) return;
    const anchor = this.placer.anchors.get(name);
    if (!anchor) throw new Error(`no anchor ${name}`);
    if (on !== null && !this.holdChoices(name).includes(on)) throw new Error(`${name} cannot be held on ${on}`);
    this.#history.record();
    const was = this.holds ?? [];
    const now = on === null ? null : { anchor, target: this.figure.target(anchor, on) };
    const held = was.some((h) => h.anchor === anchor)
      ? was.flatMap((h) => (h.anchor !== anchor ? [h] : now ? [now] : []))
      : [...was, ...(now ? [now] : [])];
    this.own.hold(held);
  }

  /** Bend the limb of `joint` (a thigh or an upper arm) to its held foot or hand, or leave it as it is. */
  setReach(joint: string, on: boolean) {
    if (!this.angles || (on && !this.canReach(joint))) return;
    this.#history.record();
    this.own.setReach(joint, on);
  }

  /**
   * Whether the limb of `joint` can bend to its place: a leg when both its heel and its ball are held, an arm when
   * one anchor of its hand is.
   */
  canReach(joint: string): boolean {
    return this.own.canReach(joint);
  }

  /** The thighs, by which `reach` names the legs, right then left. */
  get legs(): string[] {
    return this.own.legs;
  }

  /** The upper arms, by which `reach` names the arms, right then left; none where the rig has no shoulder rhythm. */
  get arms(): string[] {
    return this.own.arms;
  }

  /** What an anchor of the own pose is held on, as `setHold` takes it; null where it is free. */
  heldOn(name: string): string | null {
    return this.own.heldOn(name);
  }

  /** What an anchor can be held on: the floor, a pin where it has a point, and the props of the setup on stage. */
  holdChoices(name: string): string[] {
    const point = this.placer.anchors.get(name)?.joint !== null;
    const hand = !!this.meta.anchors[name]?.along; // a ring holds a hand's place on a bar (engine/rings.ts)
    const props = this.figure
      .props()
      .filter((p) => (p.kind === "band" ? false : p.kind === "ring" ? hand : point || p.kind === "box")); // a band holds nothing (engine/bands.ts)
    return ["floor", ...(point ? ["pin"] : []), ...props.map((p) => p.id)];
  }

  setAngle(joint: string, dof: string, value: number) {
    this.#history.record(`angle ${joint} ${dof}`);
    const next = copyAngles(this.angles ?? {});
    (next[joint] ??= {})[dof] = value;
    this.own.edit(next);
  }

  grip(handle: Handle): number {
    return gripOf(this.rig, this.angles ?? {}, handle.grip);
  }

  setGrip(handle: Handle, value: number) {
    this.#history.record(`grip ${handle.id}`);
    this.own.edit(setGrip(this.rig, this.angles ?? {}, handle.grip, value));
  }

  /** Rotations back to what they were when the editing started. */
  resetAngles(rotations: DofRef[]) {
    if (!this.angles || !this.base) return;
    this.#history.record();
    this.own.edit(restore(this.angles, this.base.angles, rotations), true);
  }

  /**
   * Bring one axis of a handle's place (engine/position.ts) to `value` as far as its rotations allow, like a
   * drag on the figure. The other two axes aim at `from`. Not while the figure keeps its holds.
   */
  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    if (!this.angles || this.holds) return;
    this.#history.record(`move ${handle.id} ${axis}`);
    this.own.edit(moveAxis(this.rig, this.angles, this.rootTranslation, handle, from, axis, value));
  }

  /** One axis of a handle's place back to where it was when the editing started. */
  resetPlace(handle: Handle, axis: Axis) {
    if (!this.angles || !this.base || this.holds) return;
    this.#history.record();
    this.own.edit(moveBack(this.rig, this.angles, this.rootTranslation, handle, axis, this.base), true);
  }

  /**
   * The view handed over from another body (bodies.ts): an own pose is placed anew, by its holds or on the floor. A pose,
   * clip or equipment this body has none of (another body's file or library) leaves the pose the viewer starts in, in
   * the rest of the view. Whether it shows the pose or clip the view names.
   */
  async takeView(view: Partial<DebugState>): Promise<boolean> {
    const shown = shownBy(view, this.figure);
    try {
      await this.setState(shown.view);
    } catch {
      return false;
    }
    this.own.place();
    return !shown.lacks;
  }

  /** The end of an edit of the own pose (a slider let go): a figure that keeps no holds is set down on the floor. */
  endEdit() {
    this.own.end();
  }

  /** Take hold of a handle in a pane (the comparison has one set of handles in each). */
  beginDrag(id: string, pane = 0) {
    const handle = this.handles.find((h) => h.id === id);
    if (!handle || !this.angles) return;
    this.handle = id;
    if (!handle.drag.length) return; // this one only opens its rotations
    this.#history.record();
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
    const placed = this.own.lookAhead((anchor) => this.figure.skin(anchor));
    this.own.edit(drag(this.rig, this.angles, this.rootTranslation, this.#drag.handle, target, 16, placed));
  }

  endDrag() {
    if (!this.#drag) return;
    this.#drag = null;
    this.dragging = false;
    this.#view.controls.enabled = true;
    this.own.end();
  }

  /** The own pose as an entry for rig/motion.yaml. */
  poseText(name = "my_pose"): string {
    const kept = this.angles &&
      this.holds?.length && {
        setup: this.setup,
        hold: this.placer.describe(this.holds),
        props: this.figure.props(),
        reach: this.reach,
      };
    return poseSpec(name, this.angles ?? this.figure.currentAngles(), kept || undefined);
  }

  // ---- undo (state/undo.ts)

  undo(): boolean {
    return this.#history.undo();
  }

  redo(): boolean {
    return this.#history.redo();
  }

  // What an edit is about to change: the own pose, and the clip being made as the clip maker keeps it.
  #snapshot(): Snapshot {
    return { ...this.own.snapshot(), setup: this.setup, ...this.#maker.snapshot() };
  }

  // Back to a snapshot: the clip being made, then the own pose where there was one (what was shown otherwise stays).
  #restore(s: Snapshot) {
    this.#maker.restore(s, !s.angles);
    if (!s.angles) return;
    this.#drop();
    if (s.setup !== this.setup) this.figure.showSetup(s.setup && this.figure.setups.has(s.setup) ? s.setup : null);
    this.own.restore(s);
  }

  // ---- motion files (state/files.ts)

  openFile(text: string, name: string) {
    this.figure.motion.openFile(text, name);
  }

  closeFile() {
    this.figure.motion.closeFile();
  }

  saveFile(): { name: string; text: string } {
    return this.figure.motion.saveFile();
  }

  get savable(): boolean {
    return this.figure.motion.savable;
  }

  // ---- clips made in the viewer (state/making.svelte.ts)

  makeClip(from: string | null = null) {
    this.#maker.makeClip(from);
  }

  endClip() {
    this.#maker.endClip();
  }

  renameClip(name: string) {
    this.#maker.renameClip(name);
  }

  addKey(time: number) {
    this.#maker.addKey(time);
  }

  removeKey(k: number) {
    this.#maker.removeKey(k);
  }

  moveKey(k: number, by: -1 | 1) {
    this.#maker.moveKey(k, by);
  }

  setKeyTime(k: number, time: number) {
    this.#maker.setKeyTime(k, time);
  }

  setKeyPass(k: number, on: boolean) {
    this.#maker.setKeyPass(k, on);
  }

  goToKey(k: number) {
    this.#maker.goToKey(k);
  }

  putBack() {
    this.#maker.putBack();
  }

  keyReach(k: number): string[] {
    return this.#maker.keyReach(k);
  }

  canKeyReach(k: number, joint: string): boolean {
    return this.#maker.canKeyReach(k, joint);
  }

  setKeyReach(k: number, joint: string, on: boolean) {
    this.#maker.setKeyReach(k, joint, on);
  }

  keyHeld(k: number): string[] | null {
    return this.#maker.keyHeld(k);
  }

  keyLetGo(k: number): string[] {
    return this.#maker.keyLetGo(k);
  }

  setKeyLetGo(k: number, anchor: string, on: boolean): LetGoRefused | null {
    return this.#maker.setKeyLetGo(k, anchor, on);
  }

  setClipLoop(on: boolean) {
    this.#maker.setClipLoop(on);
  }

  setClipSetup(setup: string | null) {
    this.#maker.setClipSetup(setup);
  }

  // ---- the figure under the pointer

  /**
   * A click on the figure: select the structure, or mark the point while the Debug tab is marking. In the
   * comparison the pane clicked in says which model is asked; what is selected counts in both.
   */
  click(clientX: number, clientY: number) {
    const pane = this.#view.paneAt(clientX, clientY);
    if (this.compareBodies && pane !== this.ownPane) {
      // the other body's pane: it picks on its own figure, whose cells are this one's; a mark is on this body's skin
      if (!(this.marking && this.tab === "debug"))
        this.#pickCell(this.#partner?.viewer.cellAt(clientX, clientY) ?? null);
      return;
    }
    const variant = this.compare ? PANES[pane] : this.variant;
    const figure = this.figure.models[variant]!;
    if (this.marking && this.tab === "debug") {
      const alpha = this.figure.palette.image.data as Uint8Array;
      const hit = surfaceAt(figure, this.meta, this.#view.ray(clientX, clientY, pane), alpha);
      if (hit) {
        const { cell, layer, point, vertex } = hit;
        const rest = model.restPosition(figure, layer, vertex);
        this.marks = [...this.marks, { structure: this.figure.cellName(cell), layer, point, vertex, rest }];
        this.#view.state.dirty = true;
      }
      return;
    }
    this.#pickCell(this.#cellIn(variant, pane, clientX, clientY));
  }

  #pickCell(cell: number | null) {
    if (cell === null) return;
    const patch = this.figure.patchOf.get(cell);
    if (patch) this.toggleHighlight(patchPick(patch, this.figure.cellOf, this.highlight));
    else if (this.figure.structureOf.has(cell)) this.toggleHighlight([cell]);
  }

  removeMark(index: number) {
    this.marks = this.marks.filter((_, i) => i !== index);
    this.#view.state.dirty = true;
  }

  clearMarks() {
    this.marks = [];
    this.#view.state.dirty = true;
  }

  // ---- debug state (state/debug.ts)

  state(): DebugState {
    return this.#debug.state();
  }

  stateText(): string {
    return this.#debug.stateText();
  }

  setState(s: Partial<DebugState>): Promise<void> {
    return this.#debug.setState(s);
  }

  /**
   * Frame loop: advances a playing clip, draws when something changed, then places handles and marks. `listen`: the
   * pointer on the canvas turns the camera and picks; the other body's viewer in the comparison of the sexes leaves
   * that to the viewer it is compared with.
   */
  start({ listen = true } = {}) {
    let last = performance.now();
    const frame = (now: number) => {
      const dt = ((now - last) / 1000) * this.speed;
      last = now;
      if (this.playing && this.clip) {
        const duration = this.figure.duration();
        let t = this.time + dt;
        if (t >= duration) {
          if (this.loop) t %= duration;
          else [t, this.playing] = [duration, false];
        }
        this.#applyPose(this.clip, t);
      }
      if (this.#view.state.dirty) this.render();
      this.#frame = requestAnimationFrame(frame);
    };
    frame(last);
    if (listen) this.#listen();
  }

  // ---- internals

  // The figure's side as the parts in state/ call it (state/side.ts).
  #side(): Side {
    const f = this.figure;
    return {
      figure: f,
      examples: f.examples,
      view: this.#view,
      record: (kind) => this.#history.record(kind),
      clearHistory: () => this.#history.clear(),
      own: f.own,
      takeOver: () => f.takeOver(),
      putOn: (setup) => f.putOn(setup),
      applyPose: (...args) => this.#applyPose(...args),
      whenPlaced: (key, then) => this.#whenPlaced(key, then),
      showSetup: (name) => f.showSetup(name),
      hasSetup: (name) => f.setups.has(name),
      showUse: (from) => f.showUse(from),
      setClips: () => f.setClips(),
      open: (opened) => this.#open(opened),
      addSetup: (name, props) => f.addSetup(name, props),
      show: (...args) => this.#show(...args),
      hasModel: (variant) => !!f.models[variant],
      currentAngles: () => f.currentAngles(),
      currentPose: () => model.currentPose(f.model),
      applyLook: () => this.#applyLook(),
      restretch: () => f.restretch(),
      repaint: () => f.repaint(),
      fileOf: (key) => f.motion.fileOf(key),
      keyOf: (kind, ref) => f.motion.keyOf(kind, ref),
      refOf: (kind, key) => f.motion.refOf(kind, key),
      takenAlong: (file, names) => f.motion.takenAlong(file, names),
      shelfSetups: () => f.motion.shelfSetups,
      props: () => f.props(),
      rebuildMaking: (making, key) => this.#maker.rebuild(making, key),
    };
  }

  // What was shown, as the files now give it: a pose or clip by its key, or the pose the viewer starts in where it
  // is gone. An own pose stays, without the equipment and holds of a setup that is gone.
  #reshow() {
    if (this.angles) {
      const gone = this.setup && !this.figure.setups.has(this.setup);
      this.figure.showSetup(gone ? null : this.setup);
      if (gone) this.letGo();
      return;
    }
    const key = this.clip;
    const clip = key && this.clips[key];
    if (key && clip) {
      // a clip of the file opened anew has its frames placed anew; the figure stays as it was meanwhile
      const time = Math.min(this.time, clip.duration);
      if (this.figure.unplaced(key)) [this.figure.clip, this.playing] = [null, false];
      void this.#whenPlaced(key, () => this.#applyPose(key, time));
    } else if (this.clip) this.closeClip();
    else this.#applyPose(null, 0, this.pose && this.poses[this.pose] ? this.pose : this.poses.stand ? "stand" : "rest");
  }

  // The theme on the page and on the stage, and the scene options.
  #applyLook() {
    const theme = look.resolveTheme(this.theme);
    document.documentElement.dataset.theme = theme;
    const { centre, ...scene } = this.scene;
    this.#view.setLook({ theme, ...scene });
    this.figure.applyCentre(centre === "on", theme);
  }

  // The handles and marks as each pane draws them: the same points through the one camera.
  #place() {
    const panes = this.#view.panes();
    const mine = (k: number) => !this.compareBodies || k === this.ownPane; // the other body's pane shows none of these
    const handles = panes.map(() => ({}) as Record<string, [number, number]>);
    const points: THREE.Vector3[] = [];
    if (this.editing && this.angles && this.uiVisible) {
      const world = this.rig.world(this.rig.solve(this.angles), this.rootTranslation);
      points.push(...this.handles.map((h) => handlePoint(this.rig, world, h)));
      panes.forEach(
        (_, k) => mine(k) && this.#view.project(points, k).forEach((p, i) => (handles[k][this.handles[i].id] = p)),
      );
    }
    const at = this.uiVisible ? this.marks.map((m) => new THREE.Vector3(...m.point)) : [];
    const marks = panes.map((_, k) => (at.length && mine(k) ? this.#view.project(at, k) : []));
    const shows = points.length > 0 || at.length > 0;
    if (shows || this.#shows || this.compare || this.compareBodies || this.screen.panes.length > 1) {
      this.screen = { panes, handles, marks };
    }
    this.#shows = shows;
  }

  // ---- the comparison of the sexes

  // The other body's viewer on a canvas of its own, laid over its pane before its view measures it.
  async #openPartner(body: BodyId): Promise<Partner> {
    const canvas = document.createElement("canvas");
    canvas.className = "partner";
    canvas.setAttribute("aria-hidden", "true"); // the stage's canvas is the control; this one only draws
    this.canvas.after(canvas);
    this.#layOver(canvas);
    try {
      return { viewer: await Viewer.load(canvas, this.#base, this.#shelf, { body, partner: true }), canvas };
    } catch (error) {
      canvas.remove();
      throw error;
    }
  }

  #leaveBodies() {
    this.#ticket++;
    this.#other?.stop();
    this.#other = null;
    this.#partner?.viewer.dispose();
    this.#partner?.canvas.remove();
    this.#partner = null;
    this.compareBodies = false;
    this.partnerLoading = false;
    this.#view.split(this.compare);
    this.#view.state.dirty = true;
  }

  // The other body's canvas over its pane, at the place and size of the pane in this canvas.
  #layOver(canvas: HTMLCanvasElement) {
    const pane = this.#view.panes()[1 - this.ownPane];
    const style = `left: ${pane.x}px; top: ${pane.y}px; width: ${pane.width}px; height: ${pane.height}px`;
    if (canvas.getAttribute("style") !== style) canvas.setAttribute("style", style);
  }

  // The other body after each frame this one draws: over its pane, following this one (state/other.svelte.ts).
  #follow(partner: Partner) {
    this.#layOver(partner.canvas);
    this.#other?.follow(this.#view.camera());
  }

  // A click is a press and release in place; anything longer turns the camera.
  #listen() {
    let down: { x: number; y: number } | null = null;
    this.canvas.addEventListener("pointerdown", (e) => (down = e.button === 0 ? { x: e.clientX, y: e.clientY } : null));
    this.canvas.addEventListener("pointerup", (e) => {
      if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) this.click(e.clientX, e.clientY);
      down = null;
    });
    wireStage(this.canvas, {
      act: (action, byKey) => this.navigate(action, byKey),
      scrollUse: () => this.scrollUse,
      free: () => this.#drag === null,
    });
  }
}
