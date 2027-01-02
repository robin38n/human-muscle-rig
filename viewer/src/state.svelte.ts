import * as THREE from "three";
import { type Body, type BodyId, bodiesIn, rememberBody, startBody } from "./bodies";
import { type DebugState, type Mark } from "./debug";
import { FPS } from "./engine/keys";
import type { Centre } from "./engine/mass";
import { type Head, type Lang, type Mode, type Variant, type ViewSpec, layersOf } from "./engine/meta";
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

export const TABS = ["anatomy", "poses", "moves", "joints", "debug", "view"] as const;
export type Tab = (typeof TABS)[number];

const LANG_KEY = "hmr.lang";
const XRAY_PICK_KEY = "hmr.xrayPick";
const SCROLL_KEY = "hmr.scroll";
const TAB_KEY = "hmr.tab";
const HEAD_KEY = "hmr.head";
const PARALLEL_KEY = "hmr.parallel";
const NAME_DELAY_SECONDS = 0.09;
const NAME_AGAIN_SECONDS = 0.12;
const LEAP = 0.32;
const LONGEST_STEP = 0.25;
const OPACITY = 0.22;

const begun = (share: number) => THREE.MathUtils.smoothstep(share, 0.6, 1);

export interface PoseRequest {
  clip?: string | null;
  time?: number | null;
  pose?: string | null;
}

interface Kept {
  figure: Figure;
  maker: ClipMaker;
  marks: Mark[];
  left: { successorShowed: unknown[]; playing: boolean } | null;
}

export class Viewer {
  mode = $state<Mode>("normal");
  opacity = $state(OPACITY);
  xrayPick = $state(saved(XRAY_PICK_KEY, ["0", "1"], "0") === "1");
  scrollUse = $state<ScrollUse>(saved(SCROLL_KEY, ["turn", "zoom"], "turn"));
  viewNote = $state.raw<(ViewNote & { n: number }) | null>(null);
  highlight = $state.raw<ReadonlySet<number>>(new Set());
  hidden = $state.raw<ReadonlySet<number>>(new Set());
  pointed = $state.raw<{ cell: number; x: number; y: number } | null>(null);
  asked = $state.raw<{ cells: number[]; x: number; y: number; name?: string; from?: HTMLElement } | null>(null);
  resets = $state(0);
  side = $state.raw<Side>({ azimuth: 0, elevation: 0 });
  parallel = $state(false);
  goesBack = $state(false);
  stretchShown = $state(false);
  useShown = $state(false);
  useGiven = $state(false);
  deepShown = $state(false);
  otherSide = $state(false);
  roles = $state.raw<Partial<Record<Role, Record<string, number>>>>({});
  layers = $state<Record<string, boolean>>({});
  head = $state<Head>(saved(HEAD_KEY, ["face", "plain"], "face"));
  lang = $state<Lang>(saved(LANG_KEY, ["en", "de"], navigator.language.toLowerCase().startsWith("de") ? "de" : "en"));
  theme = $state<look.ThemeChoice>(look.startTheme());
  scene = $state<look.SceneOptions>(look.startScene());
  uiVisible = $state(true);
  tab = $state<Tab>("anatomy");
  playing = $state(false);
  speed = $state(1);
  loop = $state(true);
  handle = $state<string | null>(null);
  dragging = $state(false);

  marking = $state(false);
  marks = $state.raw<Mark[]>([]);

  drawn = $state(0);
  layout = $state<Layout>("one");
  otherLoading = $state(false);
  coming = $state<BodyId | null>(null);
  arrived = $state(0);
  comingModel = $state.raw<{ variant: Variant; compare: boolean } | null>(null);
  wanted = $state.raw<Partial<Record<Later, () => void>>>({});

  screen = $state.raw<{
    panes: Pane[];
    handles: Record<string, [number, number]>[];
    marks: [number, number][][];
  }>({ panes: [], handles: [], marks: [] });
  readonly bodies: BodyId[];
  readonly handles: Handle[];
  readonly canvas: HTMLCanvasElement;
  #shown = $state.raw() as Kept;
  #kept = new Map<BodyId, Promise<Kept>>();
  #pace: Pace | null = new Pace();
  #stage: THREE.Object3D | null;
  #view: View;
  #framing: Framing;
  #runs = false;
  #bent: Angles | null = null;
  #modeBeforeIsolate: Mode = "normal";
  #over: { x: number; y: number; since: number; asked: number | null } | null = null;
  #asking = false;
  #picked: number[] = [];
  #drag: { handle: Handle; plane: THREE.Plane; pane: number; start: Angles } | null = null;
  #shows = false;
  #history: History;
  #debug: DebugStates;
  #base: string;
  #shelf: string;
  #bodies: Body[];
  #loadOther: (body: BodyId) => Promise<FigureParts>;
  #other = $state.raw<OtherBody<Figure> | null>(null);
  #ticket = 0;

  static async load(
    canvas: HTMLCanvasElement,
    base: string,
    progress?: (share: number) => void,
    shelf = "./library/",
  ): Promise<Viewer> {
    const scene = new THREE.Scene();
    const most = matchMedia("(pointer: coarse)").matches ? 2 : Infinity;
    const view = createView(canvas, scene, Math.min(window.devicePixelRatio, most));
    void view.prepare(model.sampleLayer());
    const bodies = await bodiesIn(base);
    const glb = new URLSearchParams(location.search).get("glb");
    const parts = await loadFigure(base, shelf, startBody(bodies, location.search), glb, progress);
    scene.add(...Object.values(parts.figures).map((f) => f!.scene), ...parts.setups.values());
    const pickers = pickersOf(view.renderer, scene, parts);
    const viewer = new Viewer({ ...parts, bodies, canvas, view, pickers, base, shelf });
    await viewer.#wearHead();
    return viewer;
  }

  constructor(
    parts: FigureParts & {
      bodies?: Body[];
      canvas: HTMLCanvasElement;
      view: View;
      base?: string;
      shelf?: string;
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
      if (this.#runs) this.render();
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
    this.figure.applyPose(null, 0, this.figure.meta.poses.stand ? "stand" : null);
    if (saved(PARALLEL_KEY, ["0", "1"], "0") === "1") this.#view.setParallel(true);
    this.#framing.reset();
    this.#framing.forget();
    document.documentElement.lang = this.lang;
    const tab = saved(TAB_KEY, TABS, "anatomy");
    if (tab !== this.tab) this.setTab(tab);
  }

  get figure(): Figure {
    return this.#shown.figure;
  }

  get maker(): ClipMaker {
    return this.#shown.maker;
  }

  get compare(): boolean {
    return this.layout === "models";
  }

  #open(opened: Opened | null) {
    this.figure.open(opened);
    this.maker.replay();
    this.#reshow();
  }

  #show(variant: Variant, compare: boolean): Promise<void> {
    if (!this.figure.files[variant]) throw new Error(`no ${variant} model`);
    if (compare && !this.figure.hasLite) throw new Error("no lighter model to compare with");
    if (compare && blocked(this.layout, "models")) throw new Error("compare the two models or the two sexes, not both");
    this.#unwant("lite");
    const comes = (variant === "lite" || compare) && this.#figures().some((figure) => figure.missing.lite);
    this.comingModel = comes ? { variant, compare } : null;
    if (comes) {
      const back = () => (this.comingModel = null);
      return this.#want("lite", back, () => void this.#show(variant, compare));
    }
    if (variant !== this.figure.variant || compare !== this.compare) this.#draw(variant, compare);
    return Promise.resolve();
  }

  #draw(variant: Variant, compare: boolean) {
    this.figure.show(variant, compare);
    this.beside?.show(variant, false);
    this.beside?.only("none");
    if (compare || this.compare) this.#setLayout(compare ? "models" : "one");
    if (!this.modes.includes(this.mode)) this.setMode("normal");
    else this.#repaint();
  }

  get solidOnly(): boolean {
    return this.figure.variant === "lite" || this.compare;
  }

  get modes(): Mode[] {
    return this.solidOnly ? (this.figure.meta.variants?.lite?.modes ?? ["normal"]) : MODES;
  }

  get editing() {
    return this.tab === "joints";
  }

  setTab(tab: Tab) {
    this.tab = tab;
    save(TAB_KEY, tab);
    if (tab !== "joints") {
      this.endDrag();
      this.handle = null;
    } else {
      this.setOtherSide(false);
      if (!this.figure.own.angles) this.figure.takeOver();
    }
    this.#view.state.dirty = true;
  }

  setLang(lang: Lang) {
    this.lang = lang;
    document.documentElement.lang = lang;
    save(LANG_KEY, lang);
  }

  setXrayPick(on: boolean) {
    this.xrayPick = on;
    save(XRAY_PICK_KEY, on ? "1" : "0");
  }

  setTheme(theme: look.ThemeChoice) {
    this.theme = theme;
    look.remember({ theme });
    this.#applyLook();
  }

  setScene(options: Partial<Omit<look.SceneOptions, "shading">>) {
    Object.assign(this.scene, options);
    look.remember(options);
    this.#applyLook();
  }

  get centre(): Centre {
    return this.scene.centre;
  }

  setMode(mode: Mode, opacity = this.opacity) {
    if (!MODES.includes(mode)) throw new Error(`unknown mode ${mode}`);
    if (!this.modes.includes(mode)) {
      throw new Error(`the ${this.compare ? "comparison" : `${this.figure.variant} model`} has no ${mode} mode`);
    }
    if (mode === "isolate" && this.mode !== mode) this.#modeBeforeIsolate = this.mode;
    this.mode = mode;
    this.opacity = opacity;
    for (const figure of this.#figures()) {
      if (figure.models.lite) model.setMode(figure.models.lite, mode, opacity);
      figure.applyLayers();
    }
    this.#repaint();
  }

  chooseMode(mode: Mode) {
    if (mode === this.mode) return;
    this.#keepDrawn("mode");
    this.setMode(mode);
  }

  isolate(cells: number[]) {
    if (this.solidOnly || !cells.length) return;
    if (cells.every((cell) => this.highlight.has(cell))) return this.chooseMode("isolate");
    this.#keepDrawn("highlight", "mode");
    this.setHighlight(cells);
    this.setMode("isolate");
  }

  leaveIsolate() {
    if (this.mode === "isolate") this.chooseMode(this.#modeBeforeIsolate);
  }

  #repaint() {
    for (const figure of this.#figures()) figure.repaint();
  }

  setVariant(variant: Variant): Promise<void> {
    return this.#show(variant, false);
  }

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
    const has = (cell: number) => next.figure.structureOf.has(cell);
    this.highlight = new Set([...this.highlight].filter(has));
    this.setHidden([...this.hidden].filter(has));
    if (next.left && !was.figure.clip) this.playing = next.left.playing;
    if (!next.figure.clip) this.playing = false;
    if (this.editing && !next.figure.own.angles) next.figure.takeOver();
    was.left = { successorShowed: shownOn(next.figure), playing };
    this.#history.clear();
    rememberBody(body);
  }

  get otherBody(): BodyId | undefined {
    return this.bodies.find((b) => b !== this.figure.body);
  }

  async expectEquipment() {
    const { materials, setups } = this.figure;
    await this.#view.expectRoom();
    materials.show();
    for (const setup of setups.values()) await this.#view.prepare(setup);
  }

  expectOther() {
    if (this.otherBody) this.#bring(this.otherBody).catch(() => {});
  }

  async setCompareBodies(on: boolean) {
    if (on === this.compareBodies) return;
    if (!on) return this.#leaveBodies();
    if (blocked(this.layout, "sexes")) throw new Error("compare the two models or the two sexes, not both");
    if (!this.otherBody) throw new Error("no other body is built");
    this.#leaveBodies();
    if (this.comingModel?.compare) void this.#show(this.figure.variant, this.compare);
    this.#setLayout("sexes");
    this.otherLoading = true;
    this.#view.state.dirty = true;
    const beside = await this.#accompany(this.otherBody);
    if (!beside) return;
    beside.figure.only("none");
    beside.figure.standOn(this.#stage);
    this.otherLoading = false;
    this.#view.state.dirty = true;
  }

  get beside(): Figure | null {
    return this.#other?.figure ?? null;
  }

  get other(): OtherBody<Figure> | null {
    return this.#other;
  }

  get otherLacks(): boolean {
    return this.#other?.lacks ?? false;
  }
  get compareBodies(): boolean {
    return this.layout === "sexes";
  }

  get paneUses(): PaneUse[] {
    return paneUses(this.layout, this.figure.variant, this.figure.body);
  }

  setCompare(on: boolean): Promise<void> {
    return this.#show("full", on);
  }

  setHighlight(cells: Iterable<number>) {
    this.highlight = new Set(cells);
    this.#repaint();
  }

  toggleHighlight(cells: number[]) {
    this.setHighlight(toggleCells(this.highlight, cells));
  }

  clearHighlight() {
    if (!this.highlight.size) return;
    this.#keepDrawn("highlight");
    this.setHighlight([]);
  }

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

  hide(cells: number[]) {
    if (this.solidOnly || !cells.length) return;
    this.#keepDrawn("highlight", "hidden");
    this.setHighlight([...this.highlight].filter((cell) => !cells.includes(cell)));
    this.setHidden([...this.hidden, ...cells]);
  }

  showAgain(cells: number[]) {
    if (!cells.some((cell) => this.hidden.has(cell))) return;
    this.#keepDrawn("hidden");
    this.setHidden([...this.hidden].filter((cell) => !cells.includes(cell)));
  }

  showAll() {
    if (this.mode !== "isolate") return this.showAgain([...this.hidden]);
    this.#keepDrawn("hidden", "mode");
    this.setMode(this.#modeBeforeIsolate);
    this.setHidden([]);
  }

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

  #firstLayers(): Record<string, boolean> {
    return Object.fromEntries(layersOf(this.figure.meta).map((l) => [l.id, true]));
  }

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

  setOtherSide(on: boolean) {
    if (on === this.otherSide || (on && this.editing)) return;
    this.otherSide = on;
    for (const figure of this.#figures()) figure.turnOver();
    this.#framing.across();
  }

  setRoles(roles: Partial<Record<Role, string[] | Record<string, number>>>) {
    const given = (r: Role) => {
      const ids = roles[r] ?? [];
      return Array.isArray(ids) ? Object.fromEntries(ids.map((id) => [id, 1])) : { ...ids };
    };
    this.roles = Object.fromEntries(ROLES.map((r) => [r, given(r)]).filter(([, ids]) => Object.keys(ids).length));
    this.#repaint();
  }

  setLayers(flags: Record<string, boolean>) {
    for (const [id, on] of Object.entries(flags)) if (Object.hasOwn(this.layers, id)) this.layers[id] = !!on;
    for (const figure of this.#figures()) figure.applyLayers();
  }

  setHead(head: Head, keep = true): Promise<void> {
    this.head = head;
    if (keep) save(HEAD_KEY, head);
    for (const figure of this.#figures()) figure.applyLayers();
    this.#repaint();
    return this.#wearHead();
  }

  async #wearHead() {
    if (this.head !== "plain") await this.#want("face", () => this.setHead("plain", false));
    else this.#unwant("face");
  }

  setUiVisible(on: boolean) {
    this.uiVisible = on;
    if (!on) this.endDrag();
    document.documentElement.classList.toggle("bare", !on);
    const { theme, ...scene } = on ? { theme: look.startTheme(), ...look.startScene() } : look.REFERENCE;
    this.theme = theme;
    Object.assign(this.scene, scene);
    this.#applyLook();
    this.#view.resize();
  }

  resetView() {
    this.#framing.reset(this.otherSide);
  }

  setMargins(x: number, y: number) {
    this.#framing.setMargins({ x, y });
  }

  setView(spec: ViewSpec) {
    this.#view.setView(spec);
  }

  setParallel(on: boolean) {
    this.#view.setParallel(on);
    this.parallel = on;
    save(PARALLEL_KEY, on ? "1" : "0");
  }

  setScrollUse(use: ScrollUse) {
    this.scrollUse = use;
    save(SCROLL_KEY, use);
  }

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
    this.#other?.follow();
    const { azimuth, elevation } = this.#view.shown;
    for (const figure of this.#figures()) {
      figure.shape();
      figure.placeEquipment();
      figure.placeGuides();
      figure.seenFrom(this.uiVisible ? axesOf({ azimuth, elevation }).out : null);
    }
    const { x, z } = this.figure.middle();
    this.#view.stand(x, z);
    if (azimuth !== this.side.azimuth || elevation !== this.side.elevation) this.side = { azimuth, elevation };
    this.parallel = this.#view.lens().parallel;
    this.goesBack = this.#framing.goesBack;
    const uses = this.paneUses;
    if (uses.length > 1) {
      this.#view.render((k) => this.#drawOnly(uses[k]));
      this.#drawOnly(null);
    } else this.#view.render();
    this.#place();
    this.drawn++;
  }

  selectClip(clip: string | null): Promise<void> {
    const play = () => {
      this.playing = clip !== null;
      this.loop = (clip === null ? undefined : this.figure.clips[clip]?.loop) ?? true;
      this.figure.applyPose(clip, 0);
    };
    return this.figure.whenPlaced(clip, () => this.#go(play));
  }

  closeClip() {
    this.selectPose(this.figure.meta.poses.stand ? "stand" : "rest");
  }

  selectPose(pose: string) {
    this.figure.drop();
    if (!this.figure.placeable(pose)) {
      this.playing = false;
      return;
    }
    if (this.editing && this.figure.own.angles) this.#history.record();
    this.figure.seen.add(pose);
    this.#go(() => {
      this.playing = false;
      this.figure.applyPose(null, 0, pose);
    });
  }

  pickPose(pose: string) {
    const slow = (pose.startsWith(FILE) || pose.startsWith(LIBRARY)) && !this.figure.seen.has(pose);
    if (!slow) return this.selectPose(pose);
    this.figure.later(pose, () => this.selectPose(pose));
  }

  startFrom(pose: string) {
    this.selectPose(pose);
    if (!this.figure.own.angles && this.figure.pose === pose) this.figure.takeOver();
  }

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
      this.#pass(() => this.figure.applyPose(clip, 0));
    }
    this.playing = !this.playing;
  }

  scrub(time: number) {
    this.playing = false;
    this.figure.arrive();
    this.figure.applyPose(this.figure.clip, time);
  }

  leap(edit: () => void) {
    this.#pass(edit, LEAP);
  }

  stepFrame(by: -1 | 1) {
    if (!this.figure.clip) return;
    const last = Math.floor(this.figure.duration() * FPS + 1e-6);
    this.scrub(Math.min(last, Math.max(0, Math.round(this.figure.time * FPS) + by)) / FPS);
  }

  setPose({ clip = null, time = 0, pose = null }: PoseRequest): Promise<void> {
    this.playing = false;
    const key = clip && this.figure.motion.keyOf("clip", clip);
    return this.figure.whenPlaced(key, () =>
      this.figure.applyPose(key, time ?? 0, pose && this.figure.motion.keyOf("pose", pose)),
    );
  }

  beginDrag(id: string, pane = 0) {
    const { rig, own } = this.figure;
    const handle = this.handles.find((h) => h.id === id);
    if (!handle || !own.angles) return;
    this.handle = id;
    if (!handle.drag.length) return;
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

  #snapshot(): Snapshot {
    const { setup, clip, time, pose } = this.figure;
    return { ...this.figure.own.snapshot(), setup, clip, time, pose, ...this.maker.snapshot() };
  }

  #restore(s: Snapshot) {
    const remade = s.making !== this.maker.making;
    this.maker.restore(s, !s.angles);
    if (s.angles) {
      this.figure.drop();
      this.figure.putBack(s, s.setup);
    } else if (!remade || this.figure.own.angles) this.#chosenAgain(s);
  }

  #chosenAgain({ clip, time, pose }: Snapshot) {
    const { figure } = this;
    if (clip && (clip in figure.clips || figure.model.clips.has(clip)))
      void figure.whenPlaced(clip, () => figure.applyPose(clip, time));
    else if (pose && figure.poses[pose]) figure.applyPose(null, 0, pose);
  }

  click(clientX: number, clientY: number, twice = false) {
    const pane = this.#view.paneAt(clientX, clientY);
    const use = this.paneUses[pane] ?? this.paneUses[0];
    if (!(this.marking && this.tab === "debug")) {
      if (twice) return this.comeTo(this.#picked);
      this.#picked = this.#pickedBy(this.#cellAt(use, pane, clientX, clientY));
      if (this.#picked.length) this.toggleHighlight(this.#picked);
      return;
    }
    if (use.figure === "other") return;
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

  ask(at: { x: number; y: number } | null) {
    const { left, top, width, height } = this.canvas.getBoundingClientRect();
    this.pointed = null;
    if (at) this.asked = { cells: this.#structureAt(at), ...at };
    else {
      const middle = { x: left + width / 2, y: top + height / 2 };
      this.asked = { cells: [...this.highlight].slice(-1), ...middle, from: this.canvas };
    }
  }

  chosen(): number[] {
    return this.highlight.size || !this.#over ? [...this.highlight] : this.#structureAt(this.#over);
  }

  #structureAt({ x, y }: { x: number; y: number }): number[] {
    const pane = this.#view.paneAt(x, y);
    const cell = this.#cellAt(this.paneUses[pane] ?? this.paneUses[0], pane, x, y);
    const named = cell === null ? null : this.figure.named(cell);
    return named ? [named.cell] : [];
  }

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

  #pickedBy(cell: number | null): number[] {
    if (cell === null) return [];
    const patch = this.figure.patchOf.get(cell);
    if (patch) return patchPick(patch, this.figure.cellOf, this.highlight);
    return this.figure.structureOf.has(cell) ? [cell] : [];
  }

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

  state(): DebugState {
    return this.#debug.state();
  }

  stateText(): string {
    return this.#debug.stateText();
  }

  setState(s: Partial<DebugState>): Promise<void> {
    return this.#debug.setState(s);
  }

  start() {
    this.#runs = true;
    let last = performance.now();
    const frame = (now: number) => {
      requestAnimationFrame(frame);
      const seconds = THREE.MathUtils.clamp((now - last) / 1000, 0, LONGEST_STEP);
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
    };
    frame(last);
    this.#listen();
    void this.#prepare();
  }

  async #prepare() {
    await new Promise((done) => setTimeout(done));
    const { meta, models, pickers, variant } = this.figure;
    const lite = meta.variants?.lite;
    await pickers[variant]!.prepare();
    await this.#cellSoon(this.paneUses[0], 0, 0, 0).catch(() => {});
    for (const way of ["opaque", "cutout", "depthOnly", "veil"] as const)
      await this.#view.prepare(model.layersIn(models.full!, (layer) => layer[way]));
    if (lite) await this.#view.prepare(model.sampleLayer(lite.doubleSided));
  }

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

  #unwant(part: Later): (() => void) | undefined {
    const { [part]: back, ...others } = this.wanted;
    if (back) this.wanted = others;
    return back;
  }

  #taken(): Later[] {
    const { variant, compare, head } = this.figure;
    const parts: [Later, boolean][] = [
      ["lite", variant === "lite" || compare],
      ["face", head !== "plain"],
    ];
    return parts.flatMap(([part, takes]) => (takes ? [part] : []));
  }

  get #flows(): boolean {
    return this.#runs && this.uiVisible && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  }

  #pass(change: () => void, seconds?: number): number {
    const pace = this.playing && this.figure.clip ? this.speed : 0;
    return this.figure.pass(change, { pace, seconds: this.#flows ? seconds : 0 });
  }

  #go(change: () => void) {
    this.#framing.follow(() => this.#pass(change));
  }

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

  #holdBent() {
    const { angles } = this.figure.own;
    if (this.#drag || angles === this.#bent) return;
    if (this.#bent && angles) this.#framing.hold();
    this.#bent = angles;
  }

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

  #applyLook() {
    const theme = look.resolveTheme(this.theme);
    document.documentElement.dataset.theme = theme;
    const { floor, background, shading } = this.scene;
    this.#view.setLook({ theme, floor, background, shading });
    for (const figure of this.#figures()) this.#dress(figure);
  }

  #shadeCoarser() {
    const next = SHADINGS[SHADINGS.indexOf(this.scene.shading) + 1];
    if (!next) return;
    this.scene.shading = next;
    this.#applyLook();
  }

  #dress(figure: Figure) {
    const theme = look.resolveTheme(this.theme);
    figure.applyCentre(this.scene.centre === "on", theme);
    figure.materials.setScene(theme, () => this.#view.room());
  }

  #place() {
    const { rig, own } = this.figure;
    const panes = this.#view.panes();
    const uses = this.paneUses;
    const mine = (k: number) => uses[k]?.own ?? true;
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
    loaded.catch(() => this.#kept.delete(body));
    return loaded;
  }

  async #openOther(body: BodyId): Promise<FigureParts> {
    const other = this.#bodies.find((b) => b.id === body)!;
    const parts = await loadFigure(this.#base, this.#shelf, other, null, (share) => (this.arrived = share));
    return { ...parts, pickers: pickersOf(this.#view.renderer, this.#stage as THREE.Scene, parts) };
  }

  async #accompany(body: BodyId, handed?: typeof viewInstead): Promise<Kept | null> {
    const ticket = this.#ticket;
    try {
      const other = await this.#bring(body);
      const { figure } = other;
      await figure.bring("library").catch(() => {});
      const lacking = () => this.#taken().find((part) => figure.missing[part]);
      for (let part = lacking(); part; part = lacking()) await figure.bring(part);
      if (ticket !== this.#ticket) return null;
      figure.show(this.figure.variant, false);
      if (figure.models.lite) model.setMode(figure.models.lite, this.mode, this.opacity);
      this.#dress(figure);
      if (handed && other.left && alike(other.left.successorShowed, shownOn(this.figure))) {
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

  #leaveBodies() {
    this.#ticket++;
    this.#other?.stop();
    this.beside?.standOn(null);
    this.#other = null;
    [this.coming, this.otherLoading] = [null, false];
    if (this.compareBodies) this.#setLayout("one");
    this.#view.state.dirty = true;
  }

  #figures(): Figure[] {
    return this.beside ? [this.figure, this.beside] : [this.figure];
  }

  #cellAt(use: PaneUse, pane: number, clientX: number, clientY: number): number | null {
    return this.#look(use, pane, clientX, clientY, (picker, at) => picker.cell(...at)) ?? null;
  }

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

  #setLayout(layout: Layout) {
    this.layout = layout;
    this.#view.split(layout !== "one");
  }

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

  #nameUnder(now: number) {
    const over = this.#over;
    if (!over || this.#asking || (over.asked !== null && this.drawn === over.asked)) return;
    if (now - over.since < (over.asked !== null ? NAME_AGAIN_SECONDS : this.pointed ? 0 : NAME_DELAY_SECONDS)) return;
    [this.#asking, over.asked, over.since] = [true, this.drawn, now];
    const pane = this.#view.paneAt(over.x, over.y);
    const answer = this.#cellSoon(this.paneUses[pane] ?? this.paneUses[0], pane, over.x, over.y);
    void answer
      .catch(() => null)
      .then((cell) => {
        this.#asking = false;
        const named = cell === null ? null : this.figure.named(cell);
        if (this.#over) this.pointed = named && { cell: named.cell, x: this.#over.x, y: this.#over.y };
      });
  }
}
