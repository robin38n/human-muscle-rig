import * as THREE from "three";
import { type Body, type BodyId, bodiesIn, changeBody, startBody } from "./bodies";
import { type DebugState, type Mark } from "./debug";
import { FPS } from "./engine/keys";
import type { Lang, Mode, Variant, Vec3, ViewSpec } from "./engine/meta";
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
import { surfaceAt } from "./engine/pick";
import type { Angles } from "./engine/rig";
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
import { type CameraState, createView, sameFraming, type View } from "./engine/view";
import * as look from "./look";
import { patchPick, toggleCells } from "./selection";
import { DebugStates } from "./state/debug";
import { ClipMaker } from "./state/making.svelte";
import { FILE, LIBRARY } from "./state/names";
import { OtherBody, shownBy } from "./state/other.svelte";
import { Figure, type FigureParts, loadFigure, pickersOf } from "./state/figure.svelte";
import { type Layout, type PaneUse, blocked, paneUses } from "./state/layout";
import { History, type Snapshot } from "./state/undo";
import { save, saved } from "./storage";

const MODES: Mode[] = ["normal", "xray", "isolate"];

/** Every tab; the panel shows those of the screen it is on (ui/Panel.svelte). */
export const TABS = ["anatomy", "poses", "moves", "joints", "debug", "view"] as const;
export type Tab = (typeof TABS)[number];

const LANG_KEY = "hmr.lang";
const XRAY_PICK_KEY = "hmr.xrayPick";
const SCROLL_KEY = "hmr.scroll";
const TAB_KEY = "hmr.tab";
const STEP_PAUSE = 150; // ms without another step before a pose that takes long to place is placed (pickPose)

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
  mode = $state<Mode>("normal");
  opacity = $state(0.22);
  /** In X-ray a click selects the frontmost structure, soft tissue included; off: only what is drawn solid. */
  xrayPick = $state(saved(XRAY_PICK_KEY, ["0", "1"], "0") === "1");
  /** What a two-finger scroll on the stage does; a mouse wheel's notch zooms either way (engine/navigate.ts). */
  scrollUse = $state<ScrollUse>(saved(SCROLL_KEY, ["turn", "zoom"], "turn"));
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
  /** The language chosen last time, else the browser's. */
  lang = $state<Lang>(saved(LANG_KEY, ["en", "de"], navigator.language.toLowerCase().startsWith("de") ? "de" : "en"));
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
  /** How the stage is split (state/layout.ts): one figure, the two models, or the two bodies side by side. */
  layout = $state<Layout>("one");
  /** While the other body's figure loads for the comparison of the sexes. */
  otherLoading = $state(false);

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
  /** The clip being made (state/making.svelte.ts). */
  readonly maker: ClipMaker;
  readonly bodies: BodyId[];
  readonly handles: Handle[];
  readonly canvas: HTMLCanvasElement;
  #view: View;
  #framed: CameraState | null = null; // the camera as it last framed the whole figure
  #drag: { handle: Handle; plane: THREE.Plane; pane: number } | null = null;
  #shows = false; // handles or marks were placed in the last frame (#place)
  #pick: ReturnType<typeof setTimeout> | undefined; // the pause before a pose the keys stepped to is placed (pickPose)
  #history: History; // undo and redo (state/undo.ts)
  #debug: DebugStates; // the debug state (state/debug.ts)
  #base: string; // the folders of the models and of the library (Viewer.load)
  #shelf: string;
  #bodies: Body[];
  #loadOther: (body: BodyId) => Promise<FigureParts>; // the other body's figure for the comparison of the sexes
  #other = $state.raw<OtherBody<Figure> | null>(null); // the other body in the comparison of the sexes, by its figure
  #ticket = 0;
  /**
   * Load metadata and both models of a body from `base`; ?body=<id> in the page URL picks the body (bodies.ts), and
   * ?glb=<file name> another GLB from there for the model it belongs to, and starts on that model.
   */
  static async load(canvas: HTMLCanvasElement, base: string, shelf = "./library/"): Promise<Viewer> {
    const bodies = await bodiesIn(base);
    const glb = new URLSearchParams(location.search).get("glb");
    const parts = await loadFigure(base, shelf, startBody(bodies, location.search), glb);
    const scene = new THREE.Scene();
    scene.add(...Object.values(parts.figures).map((f) => f!.scene), ...parts.setups.values());
    // a third pixel per side costs a phone twice the work and shows little
    const most = matchMedia("(pointer: coarse)").matches ? 2 : Infinity;
    const view = createView(canvas, scene, Math.min(window.devicePixelRatio, most));
    return new Viewer({ ...parts, bodies, canvas, view, pickers: pickersOf(view.renderer, scene, parts), base, shelf });
  }

  constructor(
    parts: FigureParts & {
      /** The bodies to choose from; without, the male one alone. */
      bodies?: Body[];
      canvas: HTMLCanvasElement;
      view: View;
      /** The folders of the models and of the library, for the other body's figure. */
      base?: string;
      shelf?: string;
      /** The other body's figure for the comparison of the sexes; without, it is loaded from `base`. */
      openOther?: (body: BodyId) => Promise<FigureParts>;
    },
  ) {
    this.#bodies = parts.bodies ?? [];
    this.bodies = this.#bodies.map((b) => b.id);
    this.canvas = parts.canvas;
    this.#base = parts.base ?? "./model/";
    this.#shelf = parts.shelf ?? "./library/";
    this.#loadOther = parts.openOther ?? ((body) => this.#openOther(body));
    this.#view = parts.view;
    this.figure = new Figure(parts, {
      choices: this,
      redraw: () => (this.#view.state.dirty = true),
      making: () => this.maker,
      onOwn: () => (this.playing = false),
      open: (opened) => this.#open(opened),
    });
    this.#view.setBounds(() => this.figure.bounds());
    this.handles = handles(this.figure.rig);
    this.#history = new History({ snapshot: () => this.#snapshot(), restore: (s) => this.#restore(s) });
    const shows: Pick<Figure, "applyPose" | "whenPlaced"> = {
      applyPose: (clip, time, pose) => this.#applyPose(clip, time, pose),
      whenPlaced: (key, then) => this.#whenPlaced(key, then),
    };
    this.maker = new ClipMaker(this, { ...shows, record: (kind) => this.#history.record(kind) });
    this.#debug = new DebugStates(this, {
      ...shows,
      view: this.#view,
      clearHistory: () => this.#history.clear(),
      show: (variant, compare, keepCamera) => this.#show(variant, compare, keepCamera),
      applyLook: () => this.#applyLook(),
    });
    this.figure.setClips();
    this.layers = Object.fromEntries(this.figure.meta.layers.map((l) => [l.id, true]));
    this.#applyLook();
    look.watchSystemTheme(() => this.#applyLook());
    this.setMode("normal");
    this.#applyPose(null, 0, this.figure.meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
    document.documentElement.lang = this.lang;
    const tab = saved(TAB_KEY, TABS, "anatomy");
    if (tab !== this.tab) this.setTab(tab);
  }

  /** Both models side by side, in one pose and one view (the full one is `variant` then); the solid view only. */
  get compare(): boolean {
    return this.layout === "models";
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
    this.maker.replay();
    this.#reshow();
  }

  // One model, or both: the full one is the reference of the pose then (grounding, taking over, holds).
  // Entering the comparison backs the camera off when a half would cut the figure, unless the caller sets the camera.
  #show(variant: Variant, compare: boolean, keepCamera = false) {
    if (!this.figure.models[variant]) throw new Error(`no ${variant} model`);
    if (compare && !this.figure.models.lite) throw new Error("no lighter model to compare with");
    if (compare && blocked(this.layout, "models")) throw new Error("compare the two models or the two sexes, not both");
    if (variant === this.figure.variant && compare === this.compare) return;
    const entering = compare && !this.compare;
    this.figure.show(variant, compare);
    this.beside?.show(variant, false);
    this.beside?.only("none");
    if (compare || this.compare) this.#setLayout(compare ? "models" : "one");
    if (!this.modes.includes(this.mode)) this.setMode("normal");
    else this.#repaint(); // the pickers follow the palette
    if (entering && !keepCamera) this.#view.fitBack();
  }

  #cellIn(variant: Variant, pane: number, clientX: number, clientY: number): number | null {
    const { x, y, width, height } = this.#view.pixel(clientX, clientY, pane);
    const through = this.mode === "xray" && this.xrayPick;
    return this.figure.cellIn(variant, this.#view.state.camera, x, y, width, height, through);
  }

  /** What is drawn is, or includes, the lighter model: the solid view of one part, without modes and layers. */
  get solidOnly(): boolean {
    return this.figure.variant === "lite" || this.compare;
  }

  /** The view modes of what is drawn; the lighter model has the solid view only (`meta.variants.lite.modes`). */
  get modes(): Mode[] {
    return this.solidOnly ? (this.figure.meta.variants?.lite?.modes ?? ["normal"]) : MODES;
  }

  /** Posing by hand belongs to the Joints tab: the handles show while it is open. */
  get editing() {
    return this.tab === "joints";
  }

  /** Open a tab; remembered. */
  setTab(tab: Tab) {
    this.tab = tab;
    save(TAB_KEY, tab);
    if (tab !== "joints") this.handle = null;
    else if (!this.figure.own.angles) this.figure.takeOver();
    this.#view.state.dirty = true; // redraw, which places or removes the handles
  }

  setLang(lang: Lang) {
    this.lang = lang;
    document.documentElement.lang = lang; // read with the language's rules
    save(LANG_KEY, lang);
  }

  setXrayPick(on: boolean) {
    this.xrayPick = on;
    save(XRAY_PICK_KEY, on ? "1" : "0");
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

  setMode(mode: Mode, opacity = this.opacity) {
    if (!MODES.includes(mode)) throw new Error(`unknown mode ${mode}`);
    if (!this.modes.includes(mode)) {
      throw new Error(`the ${this.compare ? "comparison" : `${this.figure.variant} model`} has no ${mode} mode`);
    }
    this.mode = mode;
    this.opacity = opacity;
    for (const figure of this.#figures())
      for (const m of Object.values(figure.models)) model.setMode(m!, mode, opacity);
    this.#repaint();
  }

  // The colours of every figure shown anew.
  #repaint() {
    for (const figure of this.#figures()) figure.repaint();
  }

  /** Draw the full model or the lighter one, in the pose and with the highlight shown now; the lighter one is solid. */
  setVariant(variant: Variant) {
    this.#show(variant, false);
  }

  /** Another body, in the view and the pose shown now: the page loads its files anew. This one ends the comparison. */
  setBody(body: BodyId) {
    if (body === this.figure.body) void this.setCompareBodies(false);
    else if (this.bodies.includes(body)) changeBody(body, this.state());
  }

  /**
   * The comparison of the sexes: the other body's figure beside this one, the male one first, in the model drawn, in
   * this pose and view, which it follows after each frame drawn; off: this body alone. Both are drawn on this stage,
   * each in its pane. Resolves once the other body shows the view.
   */
  async setCompareBodies(on: boolean) {
    if (on === this.compareBodies) return;
    if (!on) return this.#leaveBodies();
    if (blocked(this.layout, "sexes")) throw new Error("compare the two models or the two sexes, not both");
    const other = this.bodies.find((b) => b !== this.figure.body);
    if (!other) throw new Error("no other body is built");
    const ticket = ++this.#ticket;
    this.#setLayout("sexes");
    this.otherLoading = true;
    this.#view.fitBack();
    this.#view.state.dirty = true;
    let parts: FigureParts;
    try {
      parts = await this.#loadOther(other);
    } catch (error) {
      if (ticket === this.#ticket) this.#leaveBodies();
      throw error;
    }
    if (ticket !== this.#ticket) return; // left, or entered anew, while it loaded: it never came on stage
    const beside = new Figure(parts, { choices: this, redraw: () => (this.#view.state.dirty = true) });
    const stage = this.figure.model.scene.parent;
    for (const group of [...Object.values(beside.models).map((m) => m!.scene), ...beside.setups.values()]) {
      stage?.add(group);
    }
    beside.show(this.figure.variant, false);
    for (const m of Object.values(beside.models)) model.setMode(m!, this.mode, this.opacity);
    beside.applyCentre(this.scene.centre === "on", look.resolveTheme(this.theme));
    beside.only("none"); // drawn in its pane only
    this.#other = new OtherBody(this, beside);
    this.#other.follow();
    await this.#other.shown;
    this.otherLoading = false;
    this.#view.state.dirty = true;
  }

  /** The other body's figure in the comparison of the sexes; null without. */
  get beside(): Figure | null {
    return this.#other?.figure ?? null;
  }

  /** The other body in the comparison of the sexes, as it follows this one; null without. */
  get other(): OtherBody<Figure> | null {
    return this.#other;
  }

  /** While the other body cannot show what this one does, and stands as it starts instead. */
  get otherLacks(): boolean {
    return this.#other?.lacks ?? false;
  }
  /** The comparison of the sexes: the other body beside this one, the male one first (`setCompareBodies`). */
  get compareBodies(): boolean {
    return this.layout === "sexes";
  }

  /** What each pane of the layout shows: whose figure, which model, whether handles and marks, its name. */
  get paneUses(): PaneUse[] {
    return paneUses(this.layout, this.figure.variant, this.figure.body);
  }

  /** Both models side by side, the full one first, in the pose and the view shown now; off: the full model alone. */
  setCompare(on: boolean) {
    this.#show("full", on);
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
    for (const figure of this.#figures()) figure.restretch();
  }

  setUseShown(on: boolean) {
    this.useShown = on;
    this.#repaint();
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
    for (const figure of this.#figures()) figure.applyLayers();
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
    this.#framed = this.#view.camera();
  }

  /**
   * On a small stage: frame the whole figure, over the whole clip where one is shown, from the side it is looked at. Not
   * once the view was zoomed or moved by hand, which has chosen what to see, until it is reset or shows a side anew.
   * `room`: metres around it.
   */
  keepWhole(room: number) {
    this.#view.resize(); // to the stage as laid out now
    if (!this.#framed || sameFraming(this.#view.camera(), this.#framed)) {
      this.#view.surround(this.figure.reaches(), room);
      this.#framed = this.#view.camera();
    }
    this.render(); // before the page is drawn: a canvas that changed its size is empty
  }

  setView(spec: ViewSpec) {
    this.#view.setView(spec);
  }

  setScrollUse(use: ScrollUse) {
    this.scrollUse = use;
    save(SCROLL_KEY, use);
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
        this.#framed = view.camera();
        break;
      case "reset":
        this.resetView();
        break;
      case "frame": {
        const cells = new Set([...this.highlight].flatMap((c) => [c, ...(this.figure.surfaceOf.get(c) ?? [])]));
        const box = cellsBox(this.figure.model, cells, this.figure.meta.palette.cells);
        part = !box.isEmpty();
        view.frame(part ? box : figure());
        break;
      }
    }
    if (say) this.viewNote = { ...noteOf(action, view.shotView(), part), n: (this.viewNote?.n ?? 0) + 1 };
  }

  render() {
    for (const figure of this.#figures()) {
      figure.placeEquipment();
      figure.placeGuides();
    }
    // each pane draws its figure in its model, from the one camera (state/layout.ts)
    const uses = this.paneUses;
    if (uses.length > 1) {
      this.#view.render((k) => this.#drawOnly(uses[k]));
      this.#drawOnly(null);
    } else this.#view.render();
    this.#place();
    this.#other?.follow();
    this.drawn++;
  }

  // ---- poses and clips

  /** Play a clip, by key, from its start; one of the library or the open file first has its frames placed (`loading`). */
  selectClip(clip: string | null): Promise<void> {
    return this.#whenPlaced(clip, () => {
      this.playing = clip !== null;
      this.loop = (clip === null ? undefined : this.figure.clips[clip]?.loop) ?? true;
      this.#applyPose(clip, 0);
    });
  }

  /** Leave the clip for the pose the viewer starts in. */
  closeClip() {
    this.selectPose(this.figure.meta.poses.stand ? "stand" : "rest");
  }

  /** Show a pose by key; one of the library or the open file that cannot be placed stays out and is named in `failed`. */
  selectPose(pose: string) {
    this.#drop();
    this.playing = false;
    if (!this.figure.placeable(pose)) return;
    if (this.editing && this.figure.own.angles) this.#history.record(); // the own pose it takes the place of comes back with undo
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
    if (!this.figure.own.angles && this.figure.pose === pose) this.figure.takeOver();
  }

  /** Stop placing the frames of a clip; what is shown stays. */
  cancelLoad() {
    this.#drop();
  }

  togglePlay() {
    if (!this.figure.clip) return;
    const duration = this.figure.duration();
    if (!this.playing && !this.loop && this.figure.time >= duration) this.figure.time = 0; // replay from the start
    this.playing = !this.playing;
  }

  scrub(time: number) {
    this.playing = false;
    this.#applyPose(this.figure.clip, time);
  }

  /** One frame of the clip back (-1) or on (1), from the frame shown; paused. */
  stepFrame(by: -1 | 1) {
    if (!this.figure.clip) return;
    const last = Math.floor(this.figure.duration() * FPS + 1e-6);
    this.scrub(Math.min(last, Math.max(0, Math.round(this.figure.time * FPS) + by)) / FPS);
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
    const { own } = this.figure;
    own.start(angles, rootTranslation ?? own.rootTranslation, { place: !rootTranslation });
  }

  /** Back to the pose the editing started from, with its holds. */
  resetPose() {
    const { own } = this.figure;
    if (!own.base) return;
    this.#history.record();
    own.reset();
  }

  /** Give up the holds and set the figure down on the floor. */
  letGo() {
    this.#history.record();
    this.figure.own.hold(null);
  }

  /**
   * What an anchor of the own pose is held on: `floor`, `pin` (where it is now), a prop of the setup on stage by its
   * id (along a cylinder, or on the face of a box nearest the anchor), or nothing. The figure is placed anew by its
   * holds at once; letting the last one go sets it down on the floor.
   */
  setHold(name: string, on: string | null) {
    const { own, placer } = this.figure;
    if (!own.angles) return;
    const anchor = placer.anchors.get(name);
    if (!anchor) throw new Error(`no anchor ${name}`);
    if (on !== null && !this.figure.holdChoices(name).includes(on)) throw new Error(`${name} cannot be held on ${on}`);
    this.#history.record();
    own.holdOn(anchor, on === null ? null : this.figure.target(anchor, on));
  }

  /** Bend the limb of `joint` (a thigh or an upper arm) to its held foot or hand, or leave it as it is. */
  setReach(joint: string, on: boolean) {
    const { own } = this.figure;
    if (!own.angles || (on && !own.canReach(joint))) return;
    this.#history.record();
    own.setReach(joint, on);
  }

  setAngle(joint: string, dof: string, value: number) {
    this.#history.record(`angle ${joint} ${dof}`);
    const { own } = this.figure;
    const next = copyAngles(own.angles ?? {});
    (next[joint] ??= {})[dof] = value;
    own.edit(next);
  }

  grip(handle: Handle): number {
    const { rig, own } = this.figure;
    return gripOf(rig, own.angles ?? {}, handle.grip);
  }

  setGrip(handle: Handle, value: number) {
    this.#history.record(`grip ${handle.id}`);
    const { rig, own } = this.figure;
    own.edit(setGrip(rig, own.angles ?? {}, handle.grip, value));
  }

  /** Rotations back to what they were when the editing started. */
  resetAngles(rotations: DofRef[]) {
    const { own } = this.figure;
    if (!own.angles || !own.base) return;
    this.#history.record();
    own.edit(restore(own.angles, own.base.angles, rotations), true);
  }

  /**
   * Bring one axis of a handle's place (engine/position.ts) to `value` as far as its rotations allow, like a
   * drag on the figure. The other two axes aim at `from`. Not while the figure keeps its holds.
   */
  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    const { rig, own } = this.figure;
    if (!own.angles || own.holds) return;
    this.#history.record(`move ${handle.id} ${axis}`);
    own.edit(moveAxis(rig, own.angles, own.rootTranslation, handle, from, axis, value));
  }

  /** One axis of a handle's place back to where it was when the editing started. */
  resetPlace(handle: Handle, axis: Axis) {
    const { rig, own } = this.figure;
    if (!own.angles || !own.base || own.holds) return;
    this.#history.record();
    own.edit(moveBack(rig, own.angles, own.rootTranslation, handle, axis, own.base), true);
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
    this.figure.own.place();
    return !shown.lacks;
  }

  /** Take hold of a handle in a pane (the comparison has one set of handles in each). */
  beginDrag(id: string, pane = 0) {
    const { rig, own } = this.figure;
    const handle = this.handles.find((h) => h.id === id);
    if (!handle || !own.angles) return;
    this.handle = id;
    if (!handle.drag.length) return; // this one only opens its rotations
    this.#history.record();
    const world = rig.world(rig.solve(own.angles), own.rootTranslation);
    const point = handlePoint(rig, world, handle);
    const normal = this.#view.state.camera.getWorldDirection(new THREE.Vector3());
    this.#drag = { handle, plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, point), pane };
    this.#view.controls.enabled = false;
  }

  dragTo(clientX: number, clientY: number) {
    const { rig, own } = this.figure;
    if (!this.#drag || !own.angles) return;
    const target = this.#view
      .ray(clientX, clientY, this.#drag.pane)
      .intersectPlane(this.#drag.plane, new THREE.Vector3());
    if (!target) return;
    this.dragging = true;
    const placed = own.lookAhead((anchor) => this.figure.skin(anchor));
    own.edit(drag(rig, own.angles, own.rootTranslation, this.#drag.handle, target, 16, placed));
  }

  endDrag() {
    if (!this.#drag) return;
    this.#drag = null;
    this.dragging = false;
    this.#view.controls.enabled = true;
    this.figure.own.end();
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
    return { ...this.figure.own.snapshot(), setup: this.figure.setup, ...this.maker.snapshot() };
  }

  // Back to a snapshot: the clip being made, then the own pose where there was one (what was shown otherwise stays).
  #restore(s: Snapshot) {
    this.maker.restore(s, !s.angles);
    if (!s.angles) return;
    this.#drop();
    if (s.setup !== this.figure.setup)
      this.figure.showSetup(s.setup && this.figure.setups.has(s.setup) ? s.setup : null);
    this.figure.own.restore(s);
  }

  // ---- the figure under the pointer

  /**
   * A click on the figure: select the structure, or mark the point while the Debug tab is marking. In the
   * comparison the pane clicked in says which model is asked; what is selected counts in both.
   */
  click(clientX: number, clientY: number) {
    const pane = this.#view.paneAt(clientX, clientY);
    const use = this.paneUses[pane] ?? this.paneUses[0];
    if (use.figure === "other") {
      // the other body's pane: it picks on its own figure, whose cells are this one's; a mark is on this body's skin
      if (!(this.marking && this.tab === "debug")) this.#pickCell(this.#cellBeside(use, pane, clientX, clientY));
      return;
    }
    const variant = use.variant;
    const figure = this.figure.models[variant]!;
    if (this.marking && this.tab === "debug") {
      const alpha = this.figure.palette.image.data as Uint8Array;
      const hit = surfaceAt(figure, this.figure.meta, this.#view.ray(clientX, clientY, pane), alpha);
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
      if (this.playing && this.figure.clip) {
        const duration = this.figure.duration();
        let t = this.figure.time + dt;
        if (t >= duration) {
          if (this.loop) t %= duration;
          else [t, this.playing] = [duration, false];
        }
        this.#applyPose(this.figure.clip, t);
      }
      if (this.#view.state.dirty) this.render();
      requestAnimationFrame(frame);
    };
    frame(last);
    if (listen) this.#listen();
  }

  // ---- internals

  // What was shown, as the files now give it: a pose or clip by its key, or the pose the viewer starts in where it
  // is gone. An own pose stays, without the equipment and holds of a setup that is gone.
  #reshow() {
    const { figure } = this;
    if (figure.own.angles) {
      const gone = figure.setup && !figure.setups.has(figure.setup);
      figure.showSetup(gone ? null : figure.setup);
      if (gone) this.letGo();
      return;
    }
    const key = figure.clip;
    const clip = key && figure.clips[key];
    if (key && clip) {
      // a clip of the file opened anew has its frames placed anew; the figure stays as it was meanwhile
      const time = Math.min(figure.time, clip.duration);
      if (figure.unplaced(key)) [figure.clip, this.playing] = [null, false];
      void this.#whenPlaced(key, () => this.#applyPose(key, time));
    } else if (figure.clip) this.closeClip();
    else
      this.#applyPose(
        null,
        0,
        figure.pose && figure.poses[figure.pose] ? figure.pose : figure.poses.stand ? "stand" : "rest",
      );
  }

  // The theme on the page and on the stage, and the scene options.
  #applyLook() {
    const theme = look.resolveTheme(this.theme);
    document.documentElement.dataset.theme = theme;
    const { centre, ...scene } = this.scene;
    this.#view.setLook({ theme, ...scene });
    for (const figure of this.#figures()) figure.applyCentre(centre === "on", theme);
  }

  // The handles and marks as each pane draws them: the same points through the one camera.
  #place() {
    const { rig, own } = this.figure;
    const panes = this.#view.panes();
    const uses = this.paneUses;
    const mine = (k: number) => uses[k]?.own ?? true; // the other body's pane shows none of these
    const handles = panes.map(() => ({}) as Record<string, [number, number]>);
    const points: THREE.Vector3[] = [];
    if (this.editing && own.angles && this.uiVisible) {
      const world = rig.world(rig.solve(own.angles), own.rootTranslation);
      points.push(...this.handles.map((h) => handlePoint(rig, world, h)));
      panes.forEach(
        (_, k) => mine(k) && this.#view.project(points, k).forEach((p, i) => (handles[k][this.handles[i].id] = p)),
      );
    }
    const at = this.uiVisible ? this.marks.map((m) => new THREE.Vector3(...m.point)) : [];
    const marks = panes.map((_, k) => (at.length && mine(k) ? this.#view.project(at, k) : []));
    const shows = points.length > 0 || at.length > 0;
    if (shows || this.#shows || this.layout !== "one" || this.screen.panes.length > 1) {
      this.screen = { panes, handles, marks };
    }
    this.#shows = shows;
  }

  // ---- the comparison of the sexes

  // The other body's figure from the folder of the models, with pickers that draw this stage.
  async #openOther(body: BodyId): Promise<FigureParts> {
    const other = this.#bodies.find((b) => b.id === body)!;
    const parts = await loadFigure(this.#base, this.#shelf, other);
    return { ...parts, pickers: pickersOf(this.#view.renderer, this.figure.model.scene.parent as THREE.Scene, parts) };
  }

  #leaveBodies() {
    this.#ticket++;
    this.#other?.stop();
    this.#other?.figure.dispose();
    this.#other = null;
    this.#setLayout("one");
    this.otherLoading = false;
    this.#view.state.dirty = true;
  }

  // This body's figure, and the other body's beside it in the comparison of the sexes.
  #figures(): Figure[] {
    return this.beside ? [this.figure, this.beside] : [this.figure];
  }

  // The cell under a point of the other body's pane (`use`), on its figure: only it is drawn while its picker looks.
  #cellBeside(use: PaneUse, pane: number, clientX: number, clientY: number): number | null {
    const beside = this.beside;
    if (!beside) return null;
    const { x, y, width, height } = this.#view.pixel(clientX, clientY, pane);
    const through = this.mode === "xray" && this.xrayPick;
    this.#drawOnly(use);
    try {
      return beside.cellIn(use.variant, this.#view.state.camera, x, y, width, height, through);
    } finally {
      this.#drawOnly(null);
    }
  }

  // The layout, and the stage split as it says.
  #setLayout(layout: Layout) {
    this.layout = layout;
    this.#view.split(layout !== "one");
  }

  // The figures as a pane of the layout draws them (`use`): its figure in its model, the other none. Null: as they
  // stand between frames, this body's models that are on and nothing of the other body's.
  #drawOnly(use: PaneUse | null) {
    this.figure.only(use === null ? null : use.figure === "this" ? use.variant : "none");
    this.beside?.only(use?.figure === "other" ? use.variant : "none");
  }

  // A click is a press let go where it began, a finger's a little less exactly; one that moves away turns the camera, and
  // a second finger zooms it.
  #listen() {
    let press: { x: number; y: number } | null = null;
    this.canvas.addEventListener("pointerdown", (e) => {
      press = e.button === 0 && e.isPrimary ? { x: e.clientX, y: e.clientY } : null;
    });
    this.canvas.addEventListener("pointermove", (e) => {
      const slip = e.pointerType === "touch" ? 10 : 5;
      if (press && Math.hypot(e.clientX - press.x, e.clientY - press.y) >= slip) press = null;
    });
    this.canvas.addEventListener("pointerup", () => {
      if (press) this.click(press.x, press.y);
      press = null;
    });
    wireStage(this.canvas, {
      act: (action, byKey) => this.navigate(action, byKey),
      scrollUse: () => this.scrollUse,
      free: () => this.#drag === null,
    });
  }
}
