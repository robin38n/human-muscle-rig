import * as THREE from "three";
import { type Body, type BodyId, bodiesIn, rememberBody, startBody } from "./bodies";
import { type DebugState, type Mark } from "./debug";
import { FPS } from "./engine/keys";
import type { Centre } from "./engine/mass";
import { type Head, type Lang, type Mode, type Variant, type ViewSpec } from "./engine/meta";
import * as model from "./engine/model";
import type { Opened } from "./engine/motionfile";
import { type CameraAction, type ScrollUse, type ViewNote, noteOf, sideOf } from "./engine/navigate";
import { SHADINGS } from "./engine/occlusion";
import { Pace } from "./engine/pace";
import { type Pane } from "./engine/panes";
import { type Picker, createPicker, surfaceAt } from "./engine/pick";
import type { Angles } from "./engine/rig";
import { type Handle, drag, handlePoint, handles } from "./engine/solver";
import { type Role, ROLES } from "./engine/roles";
import { type Side, type Sight, axesOf } from "./engine/sight";
import { wireStage } from "./engine/stage";
import { type View, createView } from "./engine/view";
import * as look from "./look";
import { patchPick, toggleCells } from "./selection";
import { DebugStates } from "./state/debug";
import { ClipMaker } from "./state/making.svelte";
import { FILE, LIBRARY } from "./state/names";
import { OtherBody, alike, shownOn, viewInstead } from "./state/other.svelte";
import { Figure, type FigureParts, type Later, loadFigure, pickersOf } from "./state/figure.svelte";
import { Framing } from "./state/framing";
import { type Layout, type PaneUse, blocked, paneUses } from "./state/layout";
import { type Drawn, History, type Snapshot } from "./state/undo";
import { save, saved } from "./storage";

const MODES: Mode[] = ["normal", "xray", "isolate"];

/** Every tab; the panel shows those of the screen it is on (ui/Panel.svelte). */
export const TABS = ["anatomy", "poses", "moves", "joints", "debug", "view"] as const;
export type Tab = (typeof TABS)[number];

const LANG_KEY = "hmr.lang";
const XRAY_PICK_KEY = "hmr.xrayPick";
const SCROLL_KEY = "hmr.scroll";
const TAB_KEY = "hmr.tab";
const HEAD_KEY = "hmr.head";
const PARALLEL_KEY = "hmr.parallel";
const RESTS = 0.09; // seconds the pointer rests on the figure before the name of what is there shows
const AGAIN = 0.12; // and before it is asked again as the figure moves under it
const LEAP = 0.32; // seconds a figure takes to where a single edit of its pose puts it
const OPACITY = 0.22; // of the X-ray veil at first

/** How fast a clip runs at a share of the figure's way to it: it begins as the figure arrives, not before. */
const begun = (share: number) => THREE.MathUtils.smoothstep(share, 0.6, 1);

export interface PoseRequest {
  clip?: string | null;
  time?: number | null;
  pose?: string | null;
}

/** A body the viewer has loaded: its figure, and what is written on it, which stays with it while another one shows. */
interface Kept {
  figure: Figure;
  maker: ClipMaker;
  marks: Mark[];
  /** As another took its place: what that one then showed (`shownOn`), and whether its own clip played; null once it
   * takes over a view itself. */
  left: { by: unknown[]; playing: boolean } | null;
}

/**
 * App state and the actions on it. The UI reads the state; actions apply to the figure at once,
 * so a `render()` right after an action shows it.
 */
export class Viewer {
  mode = $state<Mode>("normal");
  opacity = $state(OPACITY);
  /** In X-ray a click selects the frontmost structure, soft tissue included; off: only what is drawn solid. */
  xrayPick = $state(saved(XRAY_PICK_KEY, ["0", "1"], "0") === "1");
  /** What a two-finger scroll on the stage does; a mouse wheel's notch zooms either way (engine/navigate.ts). */
  scrollUse = $state<ScrollUse>(saved(SCROLL_KEY, ["turn", "zoom"], "turn"));
  /** The last change of view by a stage key or the View menu, for the stage's live region; `n` counts them. */
  viewNote = $state.raw<(ViewNote & { n: number }) | null>(null);
  highlight = $state.raw<ReadonlySet<number>>(new Set());
  /** Structures taken away by hand, by cell, so that what lies beneath them shows; the full model's alone. */
  hidden = $state.raw<ReadonlySet<number>>(new Set());
  /** What lies under the pointer that rests on the figure, by cell, and where that is on the page: its name shows there. */
  pointed = $state.raw<{ cell: number; x: number; y: number } | null>(null);
  /**
   * What the menu was asked for of: the structures, by cell, or none beside the figure, and where on the page. Where they
   * were not pointed at on the figure, `from` has the focus back: the row or chip that has their `name`, or the figure.
   */
  asked = $state.raw<{ cells: number[]; x: number; y: number; name?: string; from?: HTMLElement } | null>(null);
  /** Counts how often all was reset (`resetAll`), for the status region. */
  resets = $state(0);
  /** The side the picture shows, in radians (engine/sight.ts), for the axes that show it too. */
  side = $state.raw<Side>({ azimuth: 0, elevation: 0 });
  /** The picture is without perspective. */
  parallel = $state(false);
  /** There is a view to go back to: the one before the last move by hand (state/framing.ts). */
  goesBack = $state(false);
  /** Show the structures the pose stretches, in the stretched colour (engine/roles.ts). */
  stretchShown = $state(false);
  /** Show the muscles the pose or clip uses, by role and intensity (`use` of the metadata, engine/roles.ts). */
  useShown = $state(false);
  /** The muscles in use as the pose or clip gives them (`use`, `effort`), not as they are worked out (engine/work.ts). */
  useGiven = $state(false);
  /** Show the deep muscles: what covers them is glass, in the solid view of the full model (engine/palette.ts). */
  deepShown = $state(false);
  /** Show the mirror image of the pose or clip, which is written for one side (engine/mirror.ts). */
  otherSide = $state(false);
  /** Roles set through `hmr.setRoles`: structure ids with their intensity, by role. */
  roles = $state.raw<Partial<Record<Role, Record<string, number>>>>({});
  layers = $state<Record<string, boolean>>({});
  /** The full model's head with its face (`meta.face`), or the plain one. */
  head = $state<Head>(saved(HEAD_KEY, ["face", "plain"], "face"));
  /** The language chosen last time, else the browser's. */
  lang = $state<Lang>(saved(LANG_KEY, ["en", "de"], navigator.language.toLowerCase().startsWith("de") ? "de" : "en"));
  theme = $state<look.ThemeChoice>(look.startTheme());
  scene = $state<look.SceneOptions>(look.startScene());
  uiVisible = $state(true);
  tab = $state<Tab>("anatomy");
  playing = $state(false);
  speed = $state(1);
  loop = $state(true);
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
  /** The body chosen while the one shown still stands in its place (`setBody`); null once it shows. */
  coming = $state<BodyId | null>(null);
  /** The share of the other body's files that is there (0 to 1). */
  arrived = $state(0);
  /** The model or the comparison chosen while the lighter one is on its way (`setVariant`, `setCompare`). */
  comingModel = $state.raw<{ variant: Variant; compare: boolean } | null>(null);
  /** The parts of the figure on their way that something chosen waits for, each with what takes the choice back. */
  wanted = $state.raw<Partial<Record<Later, () => void>>>({});

  /**
   * Canvas positions of the handles and marks in each pane, and the panes, refreshed after every frame drawn
   * while they show.
   */
  screen = $state.raw<{
    panes: Pane[];
    handles: Record<string, [number, number]>[];
    marks: [number, number][][];
  }>({ panes: [], handles: [], marks: [] });
  readonly bodies: BodyId[];
  /** The handles on the figure, the same on each body. */
  readonly handles: Handle[];
  readonly canvas: HTMLCanvasElement;
  #shown = $state.raw() as Kept; // the body shown
  #kept = new Map<BodyId, Promise<Kept>>(); // each body asked for so far: it is loaded once
  #pace: Pace | null = new Pace(); // null once a state says how the figure is shaded
  #stage: THREE.Object3D | null; // the scene drawn, which the body shown stands in
  #view: View;
  #framing: Framing; // what the view keeps in the picture (state/framing.ts)
  #runs = false; // frames are drawn one after the other (`start`), so that something can be shown on its way
  #bent: Angles | null = null; // the own pose the view was last held to
  #before: Mode = "normal"; // the mode Isolate was chosen in
  #over: { x: number; y: number; since: number; asked: number | null } | null = null; // the pointer over the stage
  #asking = false; // what lies under it is being looked up
  #picked: number[] = []; // what the last click took, by cell: a second one at once goes for the same
  #drag: { handle: Handle; plane: THREE.Plane; pane: number; start: Angles } | null = null;
  #shows = false; // handles or marks were placed in the last frame (#place)
  #history: History; // undo and redo (state/undo.ts)
  #debug: DebugStates; // the debug state (state/debug.ts)
  #base: string; // the folders of the models and of the library (Viewer.load)
  #shelf: string;
  #bodies: Body[];
  #loadOther: (body: BodyId) => Promise<FigureParts>;
  #other = $state.raw<OtherBody<Figure> | null>(null); // the other body beside this one, or about to take its place
  #ticket = 0; // the last choice of a body or of the comparison of the sexes: an earlier one gives way to it

  /**
   * Load from `base` what the first picture shows of a body (`Figure.complete` brings the rest); ?body=<id> in the page URL
   * picks the body (bodies.ts), and ?glb=<file name> another GLB from there for the model it belongs to, and starts on that
   * model. `progress` hears the share that is there (0 to 1).
   */
  static async load(
    canvas: HTMLCanvasElement,
    base: string,
    progress?: (share: number) => void,
    shelf = "./library/",
  ): Promise<Viewer> {
    const scene = new THREE.Scene();
    // a third pixel per side costs a phone twice the work and shows little
    const most = matchMedia("(pointer: coarse)").matches ? 2 : Infinity;
    const view = createView(canvas, scene, Math.min(window.devicePixelRatio, most));
    void view.prepare(model.sampleLayer()); // while the model is on its way
    const bodies = await bodiesIn(base);
    const glb = new URLSearchParams(location.search).get("glb");
    const parts = await loadFigure(base, shelf, startBody(bodies, location.search), glb, progress);
    scene.add(...Object.values(parts.figures).map((f) => f!.scene), ...parts.setups.values());
    const pickers = pickersOf(view.renderer, scene, parts);
    const viewer = new Viewer({ ...parts, bodies, canvas, view, pickers, base, shelf });
    await viewer.#wearHead(); // the one chosen last time
    return viewer;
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
      /** The other body's figure once it is asked for; without, it is loaded from `base`. */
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
    this.#shown = this.#keep(parts);
    this.#kept.set(this.figure.body, Promise.resolve(this.#shown));
    this.#stage = this.figure.model.scene.parent;
    this.#framing = new Framing(
      this.#view,
      () => this.figure,
      () => this.#flows,
    );
    this.#view.setResized((before) => {
      this.#framing.reshaped(before);
      if (this.#runs) this.render(); // before the page is drawn: a canvas of another size is empty
    });
    this.#view.setRestored(() => this.#applyLook());
    this.handles = handles(this.figure.rig);
    this.#history = new History({
      snapshot: () => this.#snapshot(),
      drawn: (step) => this.#drawn(Object.keys(step) as (keyof Drawn)[]),
      restore: (step) => ("making" in step ? this.#restore(step) : this.#redraw(step)),
    });
    this.#debug = new DebugStates(this, {
      view: this.#view,
      clearHistory: () => (this.#history.clear(), this.#framing.forget()),
      show: (variant, compare) => this.#show(variant, compare),
      applyLook: () => this.#applyLook(),
      keepShading: () => (this.#pace = null),
    });
    this.layers = this.#firstLayers();
    this.#applyLook();
    look.watchSystemTheme(() => this.#applyLook());
    this.setMode("normal");
    // relaxed stance; `rest` is the anatomical position
    this.figure.applyPose(null, 0, this.figure.meta.poses.stand ? "stand" : null);
    if (saved(PARALLEL_KEY, ["0", "1"], "0") === "1") this.#view.setParallel(true);
    this.#framing.reset();
    this.#framing.forget();
    document.documentElement.lang = this.lang;
    const tab = saved(TAB_KEY, TABS, "anatomy");
    if (tab !== this.tab) this.setTab(tab);
  }

  /** The figure of the body shown: what it shows and how (state/figure.svelte.ts); another one after `setBody`. */
  get figure(): Figure {
    return this.#shown.figure;
  }

  /** The clip being made on it (state/making.svelte.ts). */
  get maker(): ClipMaker {
    return this.#shown.maker;
  }

  /** Both models side by side, in one pose and one view (the full one is `variant` then); the solid view only. */
  get compare(): boolean {
    return this.layout === "models";
  }

  // A file opened, or none: on the figure, the clip being made played on top of it, and what is shown shown anew.
  #open(opened: Opened | null) {
    this.figure.open(opened);
    this.maker.replay();
    this.#reshow();
  }

  // One model, or both: the full one is the reference of the pose then (grounding, taking over, holds).
  #show(variant: Variant, compare: boolean) {
    if (!this.figure.files[variant]) throw new Error(`no ${variant} model`);
    if (compare && !this.figure.hasLite) throw new Error("no lighter model to compare with");
    if (compare && blocked(this.layout, "models")) throw new Error("compare the two models or the two sexes, not both");
    this.#unwant("lite");
    const comes = (variant === "lite" || compare) && this.#figures().some((figure) => figure.missing.lite);
    this.comingModel = comes ? { variant, compare } : null;
    if (comes) {
      const back = () => (this.comingModel = null);
      void this.#want("lite", back, () => this.#show(variant, compare));
      return;
    }
    if (variant === this.figure.variant && compare === this.compare) return;
    this.figure.show(variant, compare);
    this.beside?.show(variant, false);
    this.beside?.only("none");
    if (compare || this.compare) this.#setLayout(compare ? "models" : "one");
    if (!this.modes.includes(this.mode)) this.setMode("normal");
    else this.#repaint(); // the pickers follow the palette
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
    else {
      this.setOtherSide(false);
      if (!this.figure.own.angles) this.figure.takeOver();
    }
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
  setScene(options: Partial<Omit<look.SceneOptions, "shading">>) {
    Object.assign(this.scene, options);
    look.remember(options);
    this.#applyLook();
  }

  /** Whether the centre of mass is marked. */
  get centre(): Centre {
    return this.scene.centre;
  }

  setMode(mode: Mode, opacity = this.opacity) {
    if (!MODES.includes(mode)) throw new Error(`unknown mode ${mode}`);
    if (!this.modes.includes(mode)) {
      throw new Error(`the ${this.compare ? "comparison" : `${this.figure.variant} model`} has no ${mode} mode`);
    }
    if (mode === "isolate" && this.mode !== mode) this.#before = this.mode;
    this.mode = mode;
    this.opacity = opacity;
    for (const figure of this.#figures()) {
      if (figure.models.lite) model.setMode(figure.models.lite, mode, opacity);
      figure.applyLayers(); // the full model's
    }
    this.#repaint();
  }

  /** The view mode chosen by hand, which undo takes back. */
  chooseMode(mode: Mode) {
    if (mode === this.mode) return;
    this.#keepDrawn("mode");
    this.setMode(mode);
  }

  /** The bones and these structures alone, or all that is highlighted where they are among it. */
  isolate(cells: number[]) {
    if (this.solidOnly || !cells.length) return;
    if (cells.every((cell) => this.highlight.has(cell))) return this.chooseMode("isolate");
    this.#keepDrawn("highlight", "mode");
    this.setHighlight(cells);
    this.setMode("isolate");
  }

  /** Out of Isolate, to the mode before it. */
  leaveIsolate() {
    if (this.mode === "isolate") this.chooseMode(this.#before);
  }

  // The colours of every figure shown anew.
  #repaint() {
    for (const figure of this.#figures()) figure.repaint();
  }

  /** Draw the full model or the lighter one, in the pose and with the highlight shown now; the lighter one is solid. */
  setVariant(variant: Variant) {
    this.#show(variant, false);
  }

  /**
   * Another body in the place of the one shown, in its view and its pose or clip, which plays on; remembered. The one
   * shown stands on stage until the other can take its place (`coming` meanwhile) and is kept with what is written on
   * it; it comes back as it left where nothing was chosen on the other. The body shown itself: alone again, and no
   * other is coming. Resolves once the choice shows, or a later one took over; rejects, with the one shown still there,
   * where the other cannot be loaded.
   */
  async setBody(body: BodyId) {
    if (body !== this.figure.body && !this.bodies.includes(body)) throw new Error(`no ${body} body is built`);
    this.#leaveBodies();
    if (body === this.figure.body) return;
    this.coming = body;
    const next = await this.#accompany(body, viewInstead);
    if (!next) return;
    const [was, { playing }] = [this.#shown, this];
    was.marks = this.marks;
    was.figure.drop();
    was.figure.standOn(null);
    this.#leaveBodies();
    this.#shown = next;
    this.marks = next.marks;
    next.figure.standOn(this.#stage);
    next.figure.show(was.figure.variant, was.figure.compare);
    // a structure only one body has is no longer highlighted or taken away
    const has = (cell: number) => next.figure.structureOf.has(cell);
    this.highlight = new Set([...this.highlight].filter(has));
    this.setHidden([...this.hidden].filter(has)); // paints it too
    if (next.left && !was.figure.clip) this.playing = next.left.playing; // its clip, which the other had none of
    if (!next.figure.clip) this.playing = false;
    if (this.editing && !next.figure.own.angles) next.figure.takeOver();
    was.left = { by: shownOn(next.figure), playing };
    this.#history.clear();
    rememberBody(body);
  }

  /** The body that is not shown; undefined where no other is built. */
  get otherBody(): BodyId | undefined {
    return this.bodies.find((b) => b !== this.figure.body);
  }

  /** Make what the equipment is drawn with ahead, as the list opens that a pose or clip on it is chosen from. */
  async expectEquipment() {
    const { materials, setups } = this.figure;
    await this.#view.expectRoom();
    materials.show();
    for (const setup of setups.values()) await this.#view.prepare(setup);
  }

  /** Load the other body ahead, as its choice opens: it is there the sooner. */
  expectOther() {
    if (this.otherBody) this.#bring(this.otherBody).catch(() => {}); // choosing it tries again, and says why it cannot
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
    if (!this.otherBody) throw new Error("no other body is built");
    this.#leaveBodies();
    if (this.comingModel?.compare) this.#show(this.figure.variant, this.compare);
    this.#setLayout("sexes");
    this.otherLoading = true;
    this.#view.state.dirty = true;
    const beside = await this.#accompany(this.otherBody);
    if (!beside) return;
    beside.figure.only("none"); // drawn in its pane only
    beside.figure.standOn(this.#stage);
    this.otherLoading = false;
    this.#view.state.dirty = true;
  }

  /** The other body's figure in the comparison of the sexes, or about to take this one's place; null without. */
  get beside(): Figure | null {
    return this.#other?.figure ?? null;
  }

  /** The other body beside this one, as it follows it; null without. */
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

  /** Nothing highlighted any more; undo brings it back. */
  clearHighlight() {
    if (!this.highlight.size) return;
    this.#keepDrawn("highlight");
    this.setHighlight([]);
  }

  /** What Escape does on the stage: out of Isolate, else nothing highlighted any more; false where there is neither. */
  stepBack(): boolean {
    if (this.mode === "isolate") this.leaveIsolate();
    else if (this.highlight.size) this.clearHighlight();
    else return false;
    return true;
  }

  setHidden(cells: Iterable<number>) {
    this.hidden = new Set(cells);
    for (const figure of this.#figures()) figure.applyLayers();
    this.#repaint();
  }

  /** Take structures away, so that what lies beneath them shows; they are no longer highlighted. Undo brings them back. */
  hide(cells: number[]) {
    if (this.solidOnly || !cells.length) return;
    this.#keepDrawn("highlight", "hidden");
    this.setHighlight([...this.highlight].filter((cell) => !cells.includes(cell)));
    this.setHidden([...this.hidden, ...cells]);
  }

  /** Structures that were taken away back again. */
  showAgain(cells: number[]) {
    if (!cells.some((cell) => this.hidden.has(cell))) return;
    this.#keepDrawn("hidden");
    this.setHidden([...this.hidden].filter((cell) => !cells.includes(cell)));
  }

  /** All there is to see: nothing taken away any more, and out of Isolate. */
  showAll() {
    if (this.mode !== "isolate") return this.showAgain([...this.hidden]);
    this.#keepDrawn("hidden", "mode");
    this.setMode(this.#before);
    this.setHidden([]);
  }

  // Keep some of what is drawn, which is about to change, for undo.
  #keepDrawn(...parts: (keyof Drawn)[]) {
    this.#history.recordDrawn(this.#drawn(parts));
  }

  #drawn(parts: (keyof Drawn)[]): Partial<Drawn> {
    return Object.fromEntries(parts.map((part) => [part, part === "layers" ? { ...this.layers } : this[part]]));
  }

  #redraw({ highlight, hidden, mode = this.mode, opacity, layers, ...shows }: Partial<Drawn>) {
    if (highlight) this.setHighlight(highlight);
    if (layers) this.setLayers(layers);
    if (this.modes.includes(mode) && (mode !== this.mode || opacity !== undefined)) this.setMode(mode, opacity);
    if (hidden) this.setHidden(hidden);
    if (shows.useShown !== undefined) this.setUseShown(shows.useShown);
    if (shows.useGiven !== undefined) this.setUseGiven(shows.useGiven);
    if (shows.stretchShown !== undefined) this.setStretchShown(shows.stretchShown);
    if (shows.deepShown !== undefined) this.setDeepShown(shows.deepShown);
    if (shows.otherSide !== undefined) this.setOtherSide(shows.otherSide);
    if (shows.centre) this.setScene({ centre: shows.centre });
  }

  // The layers of a first visit.
  #firstLayers(): Record<string, boolean> {
    return Object.fromEntries(this.figure.meta.layers.map((l) => [l.id, true]));
  }

  /**
   * What is drawn, and the view of it, as at a first visit. What was chosen to look at stays, the pose or clip, the body,
   * the model and the files, and so does what is remembered but the centre of mass. Undo gives back all but the view, "previous" the view.
   */
  resetAll() {
    const first: Drawn = {
      ...{ highlight: new Set(), hidden: new Set(), mode: "normal", opacity: OPACITY, layers: this.#firstLayers() },
      ...{ useShown: false, useGiven: false, stretchShown: false, deepShown: false, otherSide: false, centre: "off" },
    };
    const told = (value: unknown) => JSON.stringify(value instanceof Set ? [...value] : value);
    const parts = (Object.keys(first) as (keyof Drawn)[]).filter((part) => told(this[part]) !== told(first[part]));
    if (parts.length) this.#keepDrawn(...parts);
    this.#redraw(Object.fromEntries(parts.map((part) => [part, first[part]])));
    this.resetView();
    this.resets++;
  }

  setStretchShown(on: boolean) {
    this.stretchShown = on;
    for (const figure of this.#figures()) figure.restretch();
  }

  setDeepShown(on: boolean) {
    this.deepShown = on;
    for (const figure of this.#figures()) figure.applyLayers();
    this.#repaint();
  }

  setUseShown(on: boolean) {
    this.useShown = on;
    for (const figure of this.#figures()) figure.restretch();
    this.#repaint();
  }

  setUseGiven(on: boolean) {
    this.useGiven = on;
    this.setUseShown(this.useShown);
  }

  /**
   * The other side of what is shown, from one pose or clip to the next until it is switched off; a clip plays on. The
   * camera goes across with the figure, so that a view that shows one side well shows the other as well. Not while Joints
   * is open, which works on the side written.
   */
  setOtherSide(on: boolean) {
    if (on === this.otherSide || (on && this.editing)) return;
    this.otherSide = on;
    for (const figure of this.#figures()) figure.turnOver();
    this.#framing.across();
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

  /** The full model's head; what the user chooses is remembered (`keep`), what a state says is not. */
  setHead(head: Head, keep = true) {
    this.head = head;
    if (keep) save(HEAD_KEY, head);
    for (const figure of this.#figures()) figure.applyLayers();
    this.#repaint();
    void this.#wearHead();
  }

  // The face is a file of its own, which may be on its way: the smooth head shows until then.
  async #wearHead() {
    if (this.head !== "plain") await this.#want("face", () => this.setHead("plain", false));
    else this.#unwant("face");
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

  /** The whole figure as it is posed now, from the starting direction, or from across on the other side. */
  resetView() {
    this.#framing.reset(this.otherSide);
  }

  /** Pixels the figure keeps from the stage's edges, for what lies over it there. */
  setMargins(x: number, y: number) {
    this.#framing.setMargins({ x, y });
  }

  setView(spec: ViewSpec) {
    this.#view.setView(spec);
  }

  /** The picture without perspective, as large at any depth, or with it; remembered. */
  setParallel(on: boolean) {
    this.#view.setParallel(on);
    this.parallel = on;
    save(PARALLEL_KEY, on ? "1" : "0");
  }

  setScrollUse(use: ScrollUse) {
    this.scrollUse = use;
    save(SCROLL_KEY, use);
  }

  /**
   * Move the camera (the pointer, the stage's keys, the View menu). "frame" shows the whole figure, and where that is in
   * the picture already, what is highlighted. With `say` the live region tells where the view ends. `step`: a move of its
   * own, to which the view glides; else one of many that make a movement.
   */
  navigate(action: CameraAction, say = true, step = say) {
    if (action.kind === "frame" && this.highlight.size && this.#framing.fits)
      return this.comeTo([...this.highlight], true);
    const none = action.kind === "previous" && !this.#framing.goesBack;
    if (action.kind === "reset") this.resetView();
    else this.#framing.navigate(action, step);
    if (say) this.#tell(none ? { text: "noViewBefore" } : noteOf(action, this.#view.shotView()));
  }

  #tell(note: ViewNote) {
    this.viewNote = { ...note, n: (this.viewNote?.n ?? 0) + 1 };
  }

  render() {
    const { azimuth, elevation } = this.#view.shown;
    for (const figure of this.#figures()) {
      figure.placeEquipment();
      figure.placeGuides();
      figure.seenFrom(this.uiVisible ? axesOf({ azimuth, elevation }).out : null); // the pictures of checks show it all
    }
    const { x, z } = this.figure.middle();
    this.#view.stand(x, z);
    if (azimuth !== this.side.azimuth || elevation !== this.side.elevation) this.side = { azimuth, elevation };
    this.parallel = this.#view.lens().parallel;
    this.goesBack = this.#framing.goesBack;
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
    const play = () => {
      this.playing = clip !== null;
      this.loop = (clip === null ? undefined : this.figure.clips[clip]?.loop) ?? true;
      this.figure.applyPose(clip, 0);
    };
    return this.figure.whenPlaced(clip, () => this.#go(play));
  }

  /** Leave the clip for the pose the viewer starts in. */
  closeClip() {
    this.selectPose(this.figure.meta.poses.stand ? "stand" : "rest");
  }

  /** Show a pose by key; one of the library or the open file that cannot be placed stays out and is named in `failed`. */
  selectPose(pose: string) {
    this.figure.drop();
    if (!this.figure.placeable(pose)) {
      this.playing = false;
      return;
    }
    if (this.editing && this.figure.own.angles) this.#history.record(); // the own pose it takes the place of comes back with undo
    this.figure.seen.add(pose);
    this.#go(() => {
      this.playing = false;
      this.figure.applyPose(null, 0, pose);
    });
  }

  /**
   * Show a pose the keys step to: at once where it is quick, an example or one placed before; one of the library or
   * the open file shown for the first time once the stepping pauses (`figure.placing` names it meanwhile), so that
   * holding a key places only the pose it stops at. Any other pick drops it.
   */
  pickPose(pose: string) {
    const slow = (pose.startsWith(FILE) || pose.startsWith(LIBRARY)) && !this.figure.seen.has(pose);
    if (!slow) return this.selectPose(pose);
    this.figure.later(pose, () => this.selectPose(pose));
  }

  /** An own pose to edit, started from a pose of the examples, the library or the open file, with its holds. */
  startFrom(pose: string) {
    this.selectPose(pose); // taken over at once where the Joints tab is open
    if (!this.figure.own.angles && this.figure.pose === pose) this.figure.takeOver();
  }

  /** Stop waiting for the body chosen or a part of the figure, or placing the frames of a clip; what is shown stays. */
  cancelLoad() {
    if (this.coming) return this.#leaveBodies();
    const [part] = Object.keys(this.wanted) as Later[];
    if (part) return this.#unwant(part)!();
    this.figure.drop();
  }

  togglePlay() {
    if (!this.figure.clip) return;
    const { clip, time } = this.figure;
    if (!this.playing && !this.loop && time >= this.figure.duration()) {
      this.#pass(() => this.figure.applyPose(clip, 0)); // from the start again
    }
    this.playing = !this.playing;
  }

  scrub(time: number) {
    this.playing = false;
    this.figure.arrive();
    this.figure.applyPose(this.figure.clip, time);
  }

  /** An edit that puts the figure somewhere else at once (a button, undo): it is drawn going there. */
  leap(edit: () => void) {
    this.#pass(edit, LEAP);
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
    return this.figure.whenPlaced(key, () =>
      this.figure.applyPose(key, time ?? 0, pose && this.figure.motion.keyOf("pose", pose)),
    );
  }

  // ---- posing by hand

  /** Take hold of a handle in a pane (the comparison has one set of handles in each). */
  beginDrag(id: string, pane = 0) {
    const { rig, own } = this.figure;
    const handle = this.handles.find((h) => h.id === id);
    if (!handle || !own.angles) return;
    this.handle = id;
    if (!handle.drag.length) return; // this one only opens its rotations
    this.#history.record();
    this.figure.arrive();
    const world = rig.world(rig.solve(own.angles), own.rootTranslation);
    const point = handlePoint(rig, world, handle);
    const normal = this.#view.state.camera.getWorldDirection(new THREE.Vector3());
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, point);
    this.#drag = { handle, plane, pane, start: own.angles };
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
    const { handle, start } = this.#drag;
    own.edit(drag(rig, own.angles, own.rootTranslation, handle, target, 16, placed, { body: own.body, start }));
  }

  endDrag() {
    if (!this.#drag) return;
    this.#drag = null;
    this.dragging = false;
    this.figure.own.end();
  }

  // ---- undo (state/undo.ts)

  undo(): boolean {
    let done = false;
    this.leap(() => (done = this.#history.undo()));
    return done;
  }

  redo(): boolean {
    let done = false;
    this.leap(() => (done = this.#history.redo()));
    return done;
  }

  // What an edit is about to change: the own pose, and the clip being made as the clip maker keeps it.
  #snapshot(): Snapshot {
    return { ...this.figure.own.snapshot(), setup: this.figure.setup, ...this.maker.snapshot() };
  }

  // Back to a snapshot: the clip being made, then the own pose where there was one (what was shown otherwise stays).
  #restore(s: Snapshot) {
    this.maker.restore(s, !s.angles);
    if (!s.angles) return;
    this.figure.drop();
    if (s.setup !== this.figure.setup)
      this.figure.showSetup(s.setup && this.figure.setups.has(s.setup) ? s.setup : null);
    this.figure.own.restore(s);
  }

  // ---- the figure under the pointer

  /**
   * A click on the figure: select the structure, or mark the point while the Debug tab is marking. A second one at once
   * (`twice`) comes close to the structure the first one took, which stays selected, and beside the figure shows all of
   * it. In the comparison the pane clicked in says which model is asked; what is selected counts in both.
   */
  click(clientX: number, clientY: number, twice = false) {
    const pane = this.#view.paneAt(clientX, clientY);
    const use = this.paneUses[pane] ?? this.paneUses[0];
    if (!(this.marking && this.tab === "debug")) {
      if (twice) return this.comeTo(this.#picked);
      this.#picked = this.#pickedBy(this.#cellAt(use, pane, clientX, clientY));
      if (this.#picked.length) this.toggleHighlight(this.#picked);
      return;
    }
    if (use.figure === "other") return; // a mark is on this body's skin
    const figure = this.figure.models[use.variant]!;
    const alpha = this.figure.palette.image.data as Uint8Array;
    const hit = surfaceAt(figure, this.figure.meta, this.#view.ray(clientX, clientY, pane), alpha);
    if (hit) {
      const { cell, layer, point, vertex } = hit;
      const rest = model.restPosition(figure, layer, vertex);
      this.marks = [...this.marks, { structure: this.figure.cellName(cell), layer, point, vertex, rest }];
      this.#view.state.dirty = true;
    }
  }

  /** The menu of what is at a place of the page; asked for by a key (null), of what was highlighted last. */
  ask(at: { x: number; y: number } | null) {
    const { left, top, width, height } = this.canvas.getBoundingClientRect();
    this.pointed = null;
    if (at) this.asked = { cells: this.#structureAt(at), ...at };
    else {
      const middle = { x: left + width / 2, y: top + height / 2 };
      this.asked = { cells: [...this.highlight].slice(-1), ...middle, from: this.canvas };
    }
  }

  /** What a key of the stage acts on: what is highlighted, else the structure under the pointer. */
  chosen(): number[] {
    return this.highlight.size || !this.#over ? [...this.highlight] : this.#structureAt(this.#over);
  }

  // The structure at a place of the page, by cell, as it is named there; none beside the figure.
  #structureAt({ x, y }: { x: number; y: number }): number[] {
    const pane = this.#view.paneAt(x, y);
    const cell = this.#cellAt(this.paneUses[pane] ?? this.paneUses[0], pane, x, y);
    const named = cell === null ? null : this.figure.named(cell);
    return named ? [named.cell] : [];
  }

  /**
   * Close to the structures of some cells, which are highlighted; the whole figure without any. `byName`: they were
   * chosen by name, not pointed at, so that the view turns to them where this side hardly shows them, and the live region
   * tells it.
   */
  comeTo(cells: number[], byName = false) {
    const named = cells.flatMap((cell) => this.figure.named(cell)?.cell ?? []);
    if (named.length) this.setHighlight([...this.highlight, ...named]);
    const drawn = named.flatMap((c) => [c, ...(this.figure.surfaceOf.get(c) ?? [])]);
    const part = this.figure.cornersOf(new Set(drawn));
    const { azimuth, elevation } = this.#view.sight;
    if (part.length) this.#framing.comeTo(part, byName ? (from) => this.#seen(named, from) : undefined);
    else this.#framing.navigate({ kind: "frame" }, true);
    if (!byName) return;
    const [now, view] = [this.#view.sight, this.#view.shotView()];
    const turned = now.azimuth !== azimuth || now.elevation !== elevation;
    this.#tell(turned ? sideOf(view.azimuth, view.elevation) : noteOf({ kind: "frame" }, view, part.length > 0));
  }

  // The structures that a click on a cell takes.
  #pickedBy(cell: number | null): number[] {
    if (cell === null) return [];
    const patch = this.figure.patchOf.get(cell);
    if (patch) return patchPick(patch, this.figure.cellOf, this.highlight);
    return this.figure.structureOf.has(cell) ? [cell] : [];
  }

  // How much is seen of some structures from each of some sights, in the pose and the view chosen.
  #seen(cells: number[], from: Sight[]): number[] {
    this.#drawOnly(
      this.paneUses.find((use) => use.figure === "this")!,
      true,
    );
    try {
      const cameras = from.map((sight) => this.#view.cameraOf(sight));
      return this.figure.seenBy(cameras, cells);
    } finally {
      this.#drawOnly(null);
    }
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
   * Frame loop: the clip, the figures and the view go on, what changed is drawn, then handles and marks are placed. From
   * here on the pointer on the canvas turns the camera and picks, and what is chosen is shown on the way there.
   */
  start() {
    this.#runs = true;
    let last = performance.now();
    const frame = (now: number) => {
      const seconds = (now - last) / 1000;
      last = now;
      if (this.#pace?.behind(now / 1000, this.#view.busy)) this.#shadeCoarser();
      if (this.playing && this.figure.clip) this.#play(seconds);
      for (const figure of this.#figures()) figure.tick(now / 1000);
      this.#view.tick(now / 1000);
      this.#framing.tick(seconds);
      this.#holdBent();
      const { dirty } = this.#view.state;
      if (dirty) this.render();
      this.#nameUnder(now / 1000);
      this.#pace?.end(dirty, performance.now() / 1000);
      requestAnimationFrame(frame);
    };
    frame(last);
    this.#listen();
    void this.#prepare();
  }

  // ---- internals

  // The programs of what may be asked for next, the name at the pointer, a view mode or the lighter model, one after the
  // other while the figure is turned already.
  async #prepare() {
    await new Promise((done) => setTimeout(done)); // the interface comes first
    const { meta, models, pickers, variant } = this.figure;
    const lite = meta.variants?.lite;
    await pickers[variant]!.prepare(); // the other model's has the same
    // the first time they are drawn with takes long as well; no answer where the graphics card is taken away meanwhile
    await this.#cellSoon(this.paneUses[0], 0, 0, 0).catch(() => {});
    for (const way of ["opaque", "cutout", "depthOnly", "veil"] as const)
      await this.#view.prepare(model.layersIn(models.full!, (layer) => layer[way]));
    if (lite) await this.#view.prepare(model.sampleLayer(lite.doubleSided)); // it may still be on its way
  }

  // A choice that takes a part of the figure which may be on its way (`Later`): `then` once every figure drawn has it.
  // `back` takes the choice back where that cannot be loaded, or is waited for no more (`cancelLoad`).
  async #want(part: Later, back: () => void, then?: () => void) {
    const lacking = () => this.#figures().find((figure) => figure.missing[part]);
    if (lacking()) {
      this.wanted = { ...this.wanted, [part]: back };
      try {
        for (let figure = lacking(); figure; figure = lacking()) await figure.bring(part);
      } catch {
        if (this.wanted[part] === back) this.#unwant(part)!();
        return;
      }
      if (this.wanted[part] !== back) return;
    }
    this.#unwant(part);
    then?.();
  }

  // Nothing chosen waits for a part any more; what would take the choice back is told.
  #unwant(part: Later): (() => void) | undefined {
    const { [part]: back, ...others } = this.wanted;
    if (back) this.wanted = others;
    return back;
  }

  // What the view shown takes of a figure that may be on its way.
  #taken(): Later[] {
    const { variant, compare, head } = this.figure;
    const parts: [Later, boolean][] = [
      ["lite", variant === "lite" || compare],
      ["face", head !== "plain"],
    ];
    return parts.flatMap(([part, takes]) => (takes ? [part] : []));
  }

  // Whether what is chosen is drawn on its way there: while frames are drawn, for someone who did not ask for less motion.
  get #flows(): boolean {
    return this.#runs && this.uiVisible && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  // `change` what the figure shows, and draw it going there; `seconds`: how long at most, else as long as it asks for.
  #pass(change: () => void, seconds?: number): number {
    const pace = this.playing && this.figure.clip ? this.speed : 0;
    return this.figure.pass(change, { pace, seconds: this.#flows ? seconds : 0 });
  }

  // The same for a pose or clip chosen: the view keeps the figure in the picture, or the part of it that it looks at.
  #go(change: () => void) {
    this.#framing.follow(() => this.#pass(change));
  }

  // The clip `seconds` on. One that ends somewhere else than it began goes back to run round, as a figure does.
  #play(seconds: number) {
    const { figure } = this;
    const { clip } = figure;
    const duration = figure.duration();
    const time = figure.time + seconds * this.speed * begun(figure.arrived);
    if (time < duration) figure.applyPose(clip, time);
    else if (!this.loop) {
      this.playing = false;
      figure.applyPose(clip, duration);
    } else if (figure.closes(clip!)) figure.applyPose(clip, time % duration);
    else this.#pass(() => figure.applyPose(clip, 0));
  }

  // An own pose bent out of the picture, once it is let go of: the view goes back until it is whole again.
  #holdBent() {
    const { angles } = this.figure.own;
    if (this.#drag || angles === this.#bent) return;
    if (this.#bent && angles) this.#framing.hold();
    this.#bent = angles;
  }

  // What was shown, as the files now give it: a pose or clip by its key, or the pose the viewer starts in where it
  // is gone. An own pose stays, without the equipment and holds of a setup that is gone.
  #reshow() {
    const { figure } = this;
    if (figure.own.angles) {
      const gone = figure.setup && !figure.setups.has(figure.setup);
      figure.showSetup(gone ? null : figure.setup);
      if (gone) figure.own.letGo();
      return;
    }
    const key = figure.clip;
    const clip = key && figure.clips[key];
    if (key && clip) {
      // a clip of the file opened anew has its frames placed anew; the figure stays as it was meanwhile
      const time = Math.min(figure.time, clip.duration);
      if (figure.unplaced(key)) [figure.clip, this.playing] = [null, false];
      void this.figure.whenPlaced(key, () => this.figure.applyPose(key, time));
    } else if (figure.clip) this.closeClip();
    else
      this.figure.applyPose(
        null,
        0,
        figure.pose && figure.poses[figure.pose] ? figure.pose : figure.poses.stand ? "stand" : "rest",
      );
  }

  // The theme on the page and on the stage, and the scene options.
  #applyLook() {
    const theme = look.resolveTheme(this.theme);
    document.documentElement.dataset.theme = theme;
    const { floor, background, shading } = this.scene;
    this.#view.setLook({ theme, floor, background, shading });
    for (const figure of this.#figures()) this.#dress(figure);
  }

  // The graphics card does not keep up: the next shading, which asks less of it, for as long as the page is open.
  #shadeCoarser() {
    const next = SHADINGS[SHADINGS.indexOf(this.scene.shading) + 1];
    if (!next) return;
    this.scene.shading = next;
    this.#applyLook();
  }

  // The scene as it shows on a figure and its equipment.
  #dress(figure: Figure) {
    const theme = look.resolveTheme(this.theme);
    figure.applyCentre(this.scene.centre === "on", theme);
    figure.materials.setScene(theme, () => this.#view.room());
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
      const stands = this.figure.arrived === 1;
      const world = stands ? rig.world(rig.solve(own.angles), own.rootTranslation) : this.figure.world(true);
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

  // ---- the two bodies

  // A body's figure as this viewer shows it, and the clip maker on it. What it is asked for while it stands beside the
  // one shown is not the user's doing: that neither stops a clip nor is taken over to edit.
  #keep(parts: FigureParts): Kept {
    let maker: ClipMaker | undefined;
    const figure: Figure = new Figure(parts, {
      choices: this,
      redraw: () => (this.#view.state.dirty = true),
      making: () => maker,
      onOwn: () => {
        if (this.figure === figure) this.playing = false;
      },
      onTake: () => this.setOtherSide(false),
      open: (opened) => this.#open(opened),
      record: (kind) => this.#history.record(kind),
      editing: () => this.editing && this.figure === figure,
      picker: (drawn) => createPicker(this.#view.renderer, this.#stage as THREE.Scene, drawn, parts.meta),
      joined: () => this.#dress(figure),
    });
    maker = new ClipMaker(this, figure, { record: () => this.#history.record() });
    return { figure, maker, marks: [], left: null };
  }

  // A body as it is kept, loaded when it is first asked for.
  #bring(body: BodyId): Promise<Kept> {
    const known = this.#kept.get(body);
    if (known) return known;
    this.arrived = 0;
    const loaded = this.#loadOther(body).then((parts) => {
      const kept = this.#keep(parts);
      void kept.figure.complete();
      return kept;
    });
    this.#kept.set(body, loaded);
    loaded.catch(() => this.#kept.delete(body)); // asked for again, it is loaded anew
    return loaded;
  }

  // The other body's figure from the folder of the models, with pickers that draw this stage.
  async #openOther(body: BodyId): Promise<FigureParts> {
    const other = this.#bodies.find((b) => b.id === body)!;
    const parts = await loadFigure(this.#base, this.#shelf, other, null, (share) => (this.arrived = share));
    return { ...parts, pickers: pickersOf(this.#view.renderer, this.#stage as THREE.Scene, parts) };
  }

  // The other body beside this one, not yet on stage: it takes this one's view, or what `handed` makes of it, and
  // follows it. Resolves once it shows the view, with null where a later choice took over.
  async #accompany(body: BodyId, handed?: typeof viewInstead): Promise<Kept | null> {
    const ticket = this.#ticket;
    try {
      const other = await this.#bring(body);
      const { figure } = other;
      await figure.bring("library").catch(() => {}); // whether it has the pose or clip shown; it shows without one too
      const lacking = () => this.#taken().find((part) => figure.missing[part]);
      for (let part = lacking(); part; part = lacking()) await figure.bring(part);
      if (ticket !== this.#ticket) return null;
      figure.show(this.figure.variant, false); // its full model's layers and mode (`applyLayers`)
      if (figure.models.lite) model.setMode(figure.models.lite, this.mode, this.opacity);
      this.#dress(figure);
      if (handed && other.left && alike(other.left.by, shownOn(this.figure))) {
        figure.follow(this.figure.clip, this.figure.time);
        return other;
      }
      other.left = null;
      this.#other = new OtherBody(this, figure, handed);
      await this.#other.caughtUp();
      return ticket === this.#ticket ? other : null;
    } catch (error) {
      if (ticket !== this.#ticket) return null;
      this.#leaveBodies();
      throw error;
    }
  }

  // The body shown alone again: the other one leaves the stage, or comes no more, and is kept.
  #leaveBodies() {
    this.#ticket++;
    this.#other?.stop();
    this.beside?.standOn(null);
    this.#other = null;
    [this.coming, this.otherLoading] = [null, false];
    if (this.compareBodies) this.#setLayout("one");
    this.#view.state.dirty = true;
  }

  // The figure of the body shown, and of the other one while that stands beside it.
  #figures(): Figure[] {
    return this.beside ? [this.figure, this.beside] : [this.figure];
  }

  // The cell under a point of a pane, on the figure and in the model it draws (`use`): only that is drawn while the
  // picker looks. The other body's cells are this one's.
  #cellAt(use: PaneUse, pane: number, clientX: number, clientY: number): number | null {
    return this.#look(use, pane, clientX, clientY, (picker, at) => picker.cell(...at)) ?? null;
  }

  // The same without waiting for the graphics card.
  async #cellSoon(use: PaneUse, pane: number, clientX: number, clientY: number): Promise<number | null> {
    return (await this.#look(use, pane, clientX, clientY, (picker, at) => picker.cellSoon(...at))) ?? null;
  }

  #look<T>(
    use: PaneUse,
    pane: number,
    clientX: number,
    clientY: number,
    look: (picker: Picker, at: Parameters<Picker["cell"]>) => T,
  ): T | undefined {
    const figure = use.figure === "this" ? this.figure : this.beside;
    if (!figure) return undefined;
    const { x, y, width, height } = this.#view.pixel(clientX, clientY, pane);
    const through = this.mode === "xray" && this.xrayPick;
    this.#drawOnly(use, true);
    try {
      return look(figure.pickers[use.variant]!, [this.#view.state.camera, x, y, width, height, through]);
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
  #drawOnly(use: PaneUse | null, pick = false) {
    this.figure.only(use === null ? null : use.figure === "this" ? use.variant : "none", pick);
    this.beside?.only(use?.figure === "other" ? use.variant : "none", pick);
  }

  #listen() {
    wireStage(this.canvas, {
      act: (action, byKey, step) => this.navigate(action, byKey, step),
      scrollUse: () => this.scrollUse,
      free: () => this.#drag === null,
      click: ({ x, y }, twice) => this.click(x, y, twice),
      menu: (at) => this.ask(at),
      hover: (at) => this.#hover(at),
    });
  }

  #hover(at: { x: number; y: number } | null) {
    this.#over = at && { ...at, since: performance.now() / 1000, asked: null };
    if (!at) this.pointed = null;
    else if (this.pointed) this.pointed = { ...this.pointed, ...at };
  }

  // What lies under the pointer, looked up once it rests on the figure, then as it goes on from there and as the figure
  // moves under it. The page does not wait for the answer.
  #nameUnder(now: number) {
    const over = this.#over;
    if (!over || this.#asking || (over.asked !== null && this.drawn === over.asked)) return;
    if (now - over.since < (over.asked !== null ? AGAIN : this.pointed ? 0 : RESTS)) return;
    [this.#asking, over.asked, over.since] = [true, this.drawn, now];
    const pane = this.#view.paneAt(over.x, over.y);
    const answer = this.#cellSoon(this.paneUses[pane] ?? this.paneUses[0], pane, over.x, over.y);
    // no answer where the graphics card was taken away meanwhile
    void answer
      .catch(() => null)
      .then((cell) => {
        this.#asking = false;
        const named = cell === null ? null : this.figure.named(cell);
        if (this.#over) this.pointed = named && { cell: named.cell, x: this.#over.x, y: this.#over.y };
      });
  }
}
