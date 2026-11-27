import * as THREE from "three";
import {
  ABOUT,
  type DebugState,
  type Mark,
  type SetupProps,
  type UseSource,
  formatState,
  nameOf,
  poseSpec,
  tidyAngles,
} from "./debug";
import {
  FLOOR,
  type Anchor,
  type Held,
  type Leg,
  type Skin,
  type Surface,
  type Target,
  Holds,
  nearPlane,
  toTarget,
  turned,
} from "./engine/holds";
import { FPS, type Played, reachOf, reaching } from "./engine/keys";
import {
  type Making,
  keyOf,
  keyTime,
  movedKey,
  passedKey,
  putBack,
  timedKey,
  unused,
  withClip,
  withKey,
  withLoop,
  withSetup,
  withoutKey,
} from "./engine/making";
import type {
  Clip,
  Hold,
  Lang,
  Meta,
  Mode,
  MotionFile,
  Patch,
  Pose,
  PoseSpec,
  PropSpec,
  Use,
  Variant,
  Vec3,
  ViewSpec,
} from "./engine/meta";
import * as model from "./engine/model";
import {
  type Opened,
  based,
  formatFile,
  freeName,
  legsSpec,
  open,
  played,
  poseOf,
  resolved,
  spelled,
  withPose,
} from "./engine/motionfile";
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
import { wireStage } from "./engine/stage";
import { Stretch } from "./engine/stretch";
import { createView, type View } from "./engine/view";
import * as look from "./look";
import { paintedCells, patchPick, surfaceCells, toggleCells } from "./selection";

const MODES: Mode[] = ["normal", "xray", "isolate"];
/** The model of each pane of the comparison: the full one on the left (or on top), the lighter one beside it. */
const PANES: Variant[] = ["full", "lite"];

// What the key of a pose or clip starts with where it is not an example's (debug.ts `nameOf`).
const FILE = "file/";
const LIBRARY = "library/";
const MAKING = "making/";
const EXAMPLE = "examples/"; // an example in a state, where its name alone would mean another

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

/** A motion file of the library (tools/viewer-assets.mjs), opened like the examples, or why it cannot be shown. */
export interface Shelf {
  name: string;
  opened: Opened | null;
  problem: string;
}

/** A group of the lists of poses and clips: the open file, a file of the library or the examples, by key. */
export interface Origin {
  id: string; // "file", "library/<file>" or "examples"
  name: string; // of the file; empty for the examples
  problem: string; // why the file cannot be shown
  poses: string[];
  clips: string[]; // the open file's without the one of the clip being made's name, which saving replaces
  hung: string[]; // its poses whose limbs hang in the pipeline
}

// What an edit of the own pose or the clip being made changes, as undo gives it back.
interface Snapshot {
  angles: Angles | null;
  rootTranslation: Vec3;
  holds: Held[] | null;
  reach: string[];
  base: Viewer["base"];
  setup: string | null;
  fixed: Held[];
  legs: Leg[];
  origin: string | null;
  making: Making | null;
  key: number | null;
  keyPose: { pose: string; angles: Angles } | null;
  from: string | null;
}

const EDIT_RUN = 1000; // ms within which edits of one kind (a slider's steps) make one step of undo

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
  /** What a two-finger scroll on the stage does; a mouse wheel's notch zooms either way (engine/navigate.ts). */
  scrollUse = $state<ScrollUse>(startScrollUse());
  /** The last change of view by a stage key or the View menu, for the stage's live region; `n` counts them. */
  viewNote = $state.raw<(ViewNote & { n: number }) | null>(null);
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
  /** A pose the keys stepped to that is placed once the stepping pauses (`pickPose`); null while none waits. */
  placing = $state<string | null>(null);
  /** The equipment on stage: that of the clip or pose shown, and still there once the pose is taken over. */
  setup = $state<string | null>(null);

  /** Own pose (named angles), shown when neither a pose of the metadata nor a clip is. */
  angles = $state.raw<Angles | null>(null);
  rootTranslation = $state.raw<Vec3>([0, 0, 0]);
  /** What keeps the own pose in place (engine/holds.ts), pins where they hold; without, it stands on the floor. */
  holds = $state.raw<Held[] | null>(null);
  /** The legs of the own pose that bend to their held feet, by thigh joint. */
  reach = $state.raw<string[]>([]);
  /** The own pose as it was when it was taken over; "Reset pose" returns to it. */
  base = $state.raw<{ angles: Angles; rootTranslation: Vec3; holds: Held[] | null; reach: string[] } | null>(null);
  /** The motion file opened on top of the examples: its poses and clips are shown with them. */
  opened = $state.raw<Opened | null>(null);
  /** The library: motion files shown beside the examples, each under its name. */
  readonly library: Shelf[];
  /** The clip being made (engine/making.ts), saved into the open file; the file's clip of its name gives way to it. */
  making = $state.raw<Making | null>(null);
  /** The clip being made as `playClip` plays it; null where it has fewer than two keys or cannot be played. */
  made = $state.raw<(Clip & { frames: Played }) | null>(null);
  /** Why the clip being made cannot be played (the runtime's message); empty where it can. */
  madeProblem = $state("");
  /** A clip of the library or the open file whose frames are being placed, and the share done (0 to 1). */
  loading = $state.raw<{ clip: string; done: number } | null>(null);
  /** Poses and clips of the library or the open file that cannot be placed, with the runtime's message, by key. */
  failed = $state.raw<{ poses: Record<string, string>; clips: Record<string, string> }>({ poses: {}, clips: {} });
  /** The chosen key of the clip being made, by index: "Put back" puts the own pose into it. */
  key = $state<number | null>(null);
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
  #examples: MotionFile; // the examples as a motion file: what an opened file builds on
  #exampleReach: { poses: Record<string, string[]>; clips: Record<string, { time: number; reach: string[] }[]> };
  #shipped: Partial<Record<Variant, Map<string, THREE.AnimationClip>>>; // each figure's clips from its GLB
  #fixed: Held[] = []; // the own pose's holds with the feet of the legs that reach pinned (Holds.pinned)
  #legs: Leg[] = [];
  #origin: string | null = null; // the pose of the opened file the own pose was taken over from
  #from: string | null = null; // the clip the clip being made was started from, by key
  #fileClips: Partial<Record<Variant, Map<string, THREE.AnimationClip>>> = {}; // the open file's clips on each figure
  // what the library adds to the examples, by key; a setup by its name, the first file's where two share one
  #shelved: {
    poses: Record<string, Pose>; // each placed when first read
    clips: Record<string, Clip & { frames: Played }>; // the frames of each placed when it is first played
    setups: Record<string, PropSpec[]>;
  } = { poses: {}, clips: {}, setups: {} };
  #loader: AbortController | null = null; // the placing of a clip's frames under way
  #pending: { clip: string; then: () => void; done: Promise<void> } | null = null; // what follows it
  #shelvedClips: Partial<Record<Variant, Map<string, THREE.AnimationClip>>> = {}; // the library's clips on each figure
  #madeClips: Partial<Record<Variant, THREE.AnimationClip>> = {}; // the clip being made on each figure
  #keyPose: { pose: string; angles: Angles } | null = null; // the own pose as a key's pose was taken over
  #pick: ReturnType<typeof setTimeout> | undefined; // a pose stepped to that waits for the stepping to pause
  #seen = new Set<string>(); // poses of the library or the open file placed once, which show at once from then on
  #past: Snapshot[] = []; // the own pose and the clip being made before each edit, the last last (undo)
  #future: Snapshot[] = []; // and after each edit undone (redo)
  #lastEdit = { kind: null as string | null, at: 0 }; // a run of one kind of edit is one step (a slider dragged)
  #loadedSetups: Map<string, THREE.Group>; // the examples' equipment, from its GLBs

  /**
   * Load metadata and both models from `base`; ?glb=<file name> in the page URL picks another GLB from there for the
   * model it belongs to, and starts on that model.
   */
  static async load(canvas: HTMLCanvasElement, base: string, shelf = "./library/"): Promise<Viewer> {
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
    const examples = async (): Promise<MotionFile> => {
      const found = meta.files.motion && (await fetch(base + meta.files.motion));
      return found && found.ok ? found.json() : {};
    };
    // the library's files as text, each read when the viewer starts; none where there is no index
    const library = async (): Promise<{ name: string; text: string }[]> => {
      try {
        const index = await fetch(`${shelf}index.json`);
        const { files: names } = (index.ok ? await index.json() : { files: [] }) as { files: string[] };
        return Promise.all(
          names.map(async (name) => ({ name, text: await (await fetch(shelf + encodeURIComponent(name))).text() })),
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
    });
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
    /** The examples as a motion file (`meta.files.motion`). */
    motion?: MotionFile;
    /** The surface points the figure rests with on a plane; without, those of the full model as loaded. */
    surface?: Surface;
    /** The library's motion files, by name, as text. */
    library?: { name: string; text: string }[];
  }) {
    this.meta = parts.meta;
    this.canvas = parts.canvas;
    this.#files = parts.files;
    this.#figures = parts.figures;
    this.variant = parts.start;
    this.#figure = parts.figures[parts.start]!;
    this.#only(null);
    this.#setups = parts.setups;
    this.#loadedSetups = new Map(parts.setups);
    this.#view = parts.view;
    this.#view.setBounds(() => this.#bounds());
    this.#palette = parts.palette;
    this.#veilPalette = parts.veilPalette;
    this.#pickers = parts.pickers;
    this.rig = new Rig(this.meta);
    this.stretch = new Stretch(this.meta, this.rig);
    this.placer = new Holds(this.meta, this.rig, parts.surface ?? ((anchor) => this.#skin(anchor)));
    this.handles = handles(this.rig);
    this.#examples = parts.motion ?? {};
    this.#exampleReach = reachOfExamples(this.rig, this.#examples);
    this.#shipped = Object.fromEntries(Object.entries(parts.figures).map(([v, f]) => [v, new Map(f.clips)]));
    this.library = (parts.library ?? []).map(({ name, text }) => this.#shelve(name, text));
    this.#setClips();
    this.#surfaceOf = surfaceCells(this.meta);
    this.#structureOf = new Map(this.meta.structures.map((s) => [s.cell, s.id]));
    this.#patchOf = new Map((this.meta.patches ?? []).map((p) => [p.cell, p]));
    this.layers = Object.fromEntries(this.meta.layers.map((l) => [l.id, true]));
    this.#applyLook();
    look.watchSystemTheme(() => this.#applyLook());
    this.setMode("normal");
    this.#applyPose(null, 0, this.meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
    document.documentElement.lang = this.lang;
    const tab = startTab();
    if (tab !== this.tab) this.setTab(tab);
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

  /** The poses by key (debug.ts): the metadata's, the library's and the open file's. */
  get poses(): Record<string, Pose> {
    const opened = this.opened; // read here, so that what reads the poses follows the open file
    return opened || this.library.length
      ? layered(this.meta.poses, this.#shelved.poses, opened ? prefixed(FILE, opened.poses) : undefined)
      : this.meta.poses;
  }

  /** The clips by key: the one being made, the open file's, the library's and the metadata's. */
  get clips(): Record<string, Clip> {
    const made = this.made ? { [MAKING + this.made.name]: this.made } : {};
    const mine = Object.fromEntries((this.opened?.clips ?? []).map((c) => [FILE + c.name, c]));
    return { ...made, ...mine, ...this.#shelved.clips, ...Object.fromEntries(this.meta.clips.map((c) => [c.name, c])) };
  }

  /** The key of the clip being made. */
  get madeKey(): string | null {
    return this.making && MAKING + this.making.name;
  }

  /** The lists of poses and clips: the open file's, each library file's and the examples, each by key. */
  get origins(): Origin[] {
    const listed = (id: string, name: string, problem: string, file: Opened | null, at: string): Origin => ({
      id,
      name,
      problem,
      poses: Object.keys(file?.poses ?? {}).map((pose) => at + pose),
      clips: (file?.clips ?? []).map((clip) => at + clip.name),
      hung: Object.keys(file?.hung ?? {}).map((pose) => at + pose),
    });
    const opened = this.opened && listed("file", this.opened.name, "", this.opened, FILE);
    const made = this.madeKey && FILE + this.making!.name;
    return [
      ...(opened ? [{ ...opened, clips: opened.clips.filter((clip) => clip !== made) }] : []),
      ...this.library.map((s) => listed(LIBRARY + s.name, s.name, s.problem, s.opened, `${LIBRARY}${s.name}/`)),
      {
        ...listed("examples", "", "", null, ""),
        poses: Object.keys(this.meta.poses),
        clips: this.meta.clips.map((c) => c.name),
      },
    ];
  }

  /** The setups a clip can be put on: the examples', the library's and the open file's. */
  get setupNames(): string[] {
    const names = [this.meta.setups, this.#shelved.setups, this.opened?.setups ?? {}].flatMap(Object.keys);
    return [...new Set(names)];
  }

  /** Posing by hand belongs to the Joints tab: the handles show while it is open. */
  get editing() {
    return this.tab === "joints";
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
    else if (!this.angles) this.#takeOver();
    else
      this.base ??= {
        angles: this.angles,
        rootTranslation: this.rootTranslation,
        holds: this.holds,
        reach: this.reach,
      };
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
    else this.#setPose(this.clip, this.time, this.pose ? this.poses[this.pose] : null);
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
    const found = from.kind === "clip" ? this.clips[from.name] : this.poses[from.name];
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
    const figure = () => model.figureBox(this.#figure);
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
        view.zoom(action.factor, action.at, this.#bounds());
        break;
      case "preset":
        view.look(PRESETS[action.preset], figure());
        break;
      case "reset":
        this.resetView();
        break;
      case "frame": {
        const cells = new Set([...this.highlight].flatMap((c) => [c, ...(this.#surfaceOf.get(c) ?? [])]));
        const box = cellsBox(this.#figure, cells, this.meta.palette.cells);
        part = !box.isEmpty();
        view.frame(part ? box : figure());
        break;
      }
    }
    if (say) this.viewNote = { ...noteOf(action, view.shotView(), part), n: (this.viewNote?.n ?? 0) + 1 };
  }

  render() {
    // in the comparison each pane draws its own figure, from the one camera
    this.#view.render(this.compare ? (pane) => this.#only(PANES[pane]) : undefined);
    if (this.compare) this.#only(null);
    this.#place();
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
    if (!this.#placeable(pose)) return;
    if (this.editing && this.angles) this.#record(); // the own pose it takes the place of comes back with undo
    this.#seen.add(pose);
    this.#applyPose(null, 0, pose);
  }

  /**
   * Show a pose the keys step to: at once where it is quick, an example or one placed before; one of the library or
   * the open file shown for the first time once the stepping pauses (`placing` names it meanwhile), so that holding a
   * key places only the pose it stops at. Any other pick drops it.
   */
  pickPose(pose: string) {
    const slow = (pose.startsWith(FILE) || pose.startsWith(LIBRARY)) && !this.#seen.has(pose);
    if (!slow) return this.selectPose(pose);
    this.#drop();
    this.placing = pose;
    this.#pick = setTimeout(() => this.selectPose(pose), STEP_PAUSE);
  }

  /** An own pose to edit, started from a pose of the examples, the library or the open file, with its holds. */
  startFrom(pose: string) {
    this.selectPose(pose); // taken over at once where the Joints tab is open
    if (!this.angles && this.pose === pose) this.#takeOver();
  }

  /** Stop placing the frames of a clip; what is shown stays. */
  cancelLoad() {
    this.#drop();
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

  /** One frame of the clip back (-1) or on (1), from the frame shown; paused. */
  stepFrame(by: -1 | 1) {
    if (!this.clip) return;
    const last = Math.floor(this.#duration() * FPS + 1e-6);
    this.scrub(Math.min(last, Math.max(0, Math.round(this.time * FPS) + by)) / FPS);
  }

  /**
   * A clip at a time, a static pose, or the rest pose when neither is given; each by key, or by name as a state names
   * it. Resolves once shown: a clip of the library or the open file first has its frames placed (`loading`).
   */
  setPose({ clip = null, time = 0, pose = null }: PoseRequest): Promise<void> {
    this.playing = false;
    const key = clip && this.#keyOf("clip", clip);
    return this.#whenPlaced(key, () => this.#applyPose(key, time ?? 0, pose && this.#keyOf("pose", pose)));
  }

  // ---- posing by hand

  /** An own pose: named angles, standing on the floor unless `rootTranslation` says otherwise. */
  setAngles(angles: Angles, rootTranslation?: Vec3) {
    this.holds = null;
    this.reach = [];
    this.#origin = null;
    this.#applyCustom(angles, rootTranslation ?? this.rootTranslation);
    if (!rootTranslation) this.ground();
    this.base = { angles, rootTranslation: this.rootTranslation, holds: null, reach: [] };
  }

  /** Back to the pose the editing started from, with its holds. */
  resetPose() {
    if (!this.base) return;
    this.#record();
    this.holds = this.base.holds;
    this.reach = this.base.reach;
    this.#applyCustom(this.base.angles, this.base.rootTranslation);
    this.#keepHolds();
  }

  /** Give up the holds and set the figure down on the floor. */
  letGo() {
    this.#record();
    this.holds = null;
    this.reach = [];
    this.#keepHolds();
    this.ground();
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
    this.#record();
    const was = this.holds ?? [];
    const now = on === null ? null : { anchor, target: this.#target(anchor, on) };
    const held = was.some((h) => h.anchor === anchor)
      ? was.flatMap((h) => (h.anchor !== anchor ? [h] : now ? [now] : []))
      : [...was, ...(now ? [now] : [])];
    this.holds = held.length ? held : null;
    this.reach = this.reach.filter((thigh) => this.canReach(thigh));
    this.#keepHolds();
    if (this.holds) this.#edit(this.angles);
    else this.ground();
  }

  /** Bend the limb of `joint` (a thigh or an upper arm) to its held foot or hand, or leave it as it is. */
  setReach(joint: string, on: boolean) {
    if (!this.angles || (on && !this.canReach(joint))) return;
    this.#record();
    this.reach = on ? [...new Set([...this.reach, joint])] : this.reach.filter((t) => t !== joint);
    this.#keepHolds();
    this.#edit(this.angles);
  }

  /**
   * Whether the limb of `joint` can bend to its place: a leg when both its heel and its ball are held, an arm when
   * one anchor of its hand is.
   */
  canReach(joint: string): boolean {
    if (this.#isArm(joint)) return this.#handHolds(joint) === 1;
    const side = joint.slice(-2);
    return ["heel", "ball"].every((part) => this.heldOn(part + side) !== null);
  }

  /** The thighs, by which `reach` names the legs, right then left. */
  get legs(): string[] {
    return ["thigh_r", "thigh_l"].filter((joint) => this.rig.index.has(joint));
  }

  /** The upper arms, by which `reach` names the arms, right then left; none where the rig has no shoulder rhythm. */
  get arms(): string[] {
    const arm = this.meta.drivers?.shoulder_rhythm?.arm;
    return arm ? ["_r", "_l"].map((side) => arm + side).filter((joint) => this.rig.index.has(joint)) : [];
  }

  #isArm(joint: string): boolean {
    return this.arms.includes(joint);
  }

  // The anchors of the own pose that are held on the hand of an upper arm (an arm reaches with exactly one).
  #handHolds(arm: string): number {
    const below = new Set([this.rig.index.get(arm)!]);
    for (const j of this.rig.joints) if (below.has(j.parent)) below.add(j.index); // parents come before children
    return (this.holds ?? []).filter(({ anchor }) => anchor.joint !== null && below.has(anchor.joint)).length;
  }

  /** What an anchor of the own pose is held on, as `setHold` takes it; null where it is free. */
  heldOn(name: string): string | null {
    const target = this.holds?.find((h) => h.anchor.name === name)?.target;
    return target ? (target.prop ?? "pin") : null;
  }

  /** What an anchor can be held on: the floor, a pin where it has a point, and the props of the setup on stage. */
  holdChoices(name: string): string[] {
    const point = this.placer.anchors.get(name)?.joint !== null;
    const props = this.#props().filter((p) => point || p.kind === "box");
    return ["floor", ...(point ? ["pin"] : []), ...props.map((p) => p.id)];
  }

  setAngle(joint: string, dof: string, value: number) {
    this.#record(`angle ${joint} ${dof}`);
    const next = copyAngles(this.angles ?? {});
    (next[joint] ??= {})[dof] = value;
    this.#edit(next);
  }

  grip(handle: Handle): number {
    return gripOf(this.rig, this.angles ?? {}, handle.grip);
  }

  setGrip(handle: Handle, value: number) {
    this.#record(`grip ${handle.id}`);
    this.#edit(setGrip(this.rig, this.angles ?? {}, handle.grip, value));
  }

  /** Rotations back to what they were when the editing started. */
  resetAngles(rotations: DofRef[]) {
    if (!this.angles || !this.base) return;
    this.#record();
    this.#edit(restore(this.angles, this.base.angles, rotations));
    this.ground();
  }

  /**
   * Bring one axis of a handle's place (engine/position.ts) to `value` as far as its rotations allow, like a
   * drag on the figure. The other two axes aim at `from`. Not while the figure keeps its holds.
   */
  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    if (!this.angles || this.holds) return;
    this.#record(`move ${handle.id} ${axis}`);
    this.#applyCustom(
      moveAxis(this.rig, this.angles, this.rootTranslation, handle, from, axis, value),
      this.rootTranslation,
    );
  }

  /** One axis of a handle's place back to where it was when the editing started. */
  resetPlace(handle: Handle, axis: Axis) {
    if (!this.angles || !this.base || this.holds) return;
    this.#record();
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
    this.#record();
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
        props: this.#props() as SetupProps,
        reach: this.reach,
      };
    return poseSpec(name, this.angles ?? this.#currentAngles(), kept || undefined);
  }

  // ---- undo

  /**
   * Undo the last edit of the own pose or the clip being made: the own pose as it was (with its holds and limbs that
   * reach), the clip being made and its chosen key. A run of one kind of edit (a slider dragged, its steps by key) is
   * one step. False where there is nothing to undo.
   */
  undo(): boolean {
    const was = this.#past.pop();
    if (!was) return false;
    this.#future.push(this.#snapshot());
    this.#restore(was);
    return true;
  }

  /** Redo the last edit undone; false where there is none. */
  redo(): boolean {
    const next = this.#future.pop();
    if (!next) return false;
    this.#past.push(this.#snapshot());
    this.#restore(next);
    return true;
  }

  // Keep what an edit is about to change, for undo; an edit of the kind and soon after the last one is the same step.
  #record(kind: string | null = null) {
    const now = performance.now();
    const same = kind !== null && kind === this.#lastEdit.kind && now - this.#lastEdit.at < EDIT_RUN;
    this.#lastEdit = { kind, at: now };
    if (same) return;
    this.#past.push(this.#snapshot());
    if (this.#past.length > 200) this.#past.shift();
    this.#future = [];
  }

  #snapshot(): Snapshot {
    return {
      angles: this.angles,
      rootTranslation: this.rootTranslation,
      holds: this.holds,
      reach: this.reach,
      base: this.base,
      setup: this.setup,
      fixed: this.#fixed,
      legs: this.#legs,
      origin: this.#origin,
      making: this.making,
      key: this.key,
      keyPose: this.#keyPose,
      from: this.#from,
    };
  }

  // Back to a snapshot: the clip being made, then the own pose where there was one (what was shown otherwise stays).
  #restore(s: Snapshot) {
    this.#lastEdit = { kind: null, at: 0 };
    [this.key, this.#keyPose, this.#from] = [s.key, s.keyPose, s.from];
    if (s.making !== this.making) this.#remake(s.making, !s.angles);
    if (!s.angles) return;
    this.#drop();
    this.holds = s.holds;
    this.reach = s.reach;
    this.#origin = s.origin;
    if (s.setup !== this.setup) this.#showSetup(s.setup && this.#setups.has(s.setup) ? s.setup : null);
    this.#applyCustom(s.angles, s.rootTranslation);
    [this.#fixed, this.#legs] = [s.fixed, s.legs];
    this.base = s.base;
  }

  // ---- motion files

  /**
   * Open a motion file (JSON in the public form) on top of the examples, in place of the one open before: its poses
   * and clips are shown with them, a name in it replacing the example's. Throws, and changes nothing, where the file
   * or what it asks for cannot be shown.
   */
  openFile(text: string, name: string) {
    this.#open(open(this.rig, this.placer, this.meta, this.#examples, parsed(text), name));
  }

  /** Close the opened file: the examples it replaced come back. */
  closeFile() {
    this.#origin = null;
    this.#open(null);
  }

  /**
   * The opened file with the clip being made and its poses in it, else with the own pose, in the public form: in the
   * place of the file's pose it was taken over from, else as `my_pose` (`my_pose_2`, …). The file stays open with
   * them, so that saving again replaces them. Without either, the file as it is. A clip being made that cannot be
   * played is not saved (`savable`).
   */
  saveFile(): { name: string; text: string } {
    const file = this.opened?.file ?? null;
    let saved: MotionFile = file ?? {};
    if (this.making) {
      if (!this.made) throw new Error(`clip ${this.making.name} cannot be played, so it is not saved`);
      saved = withClip(file, this.making);
    } else if (this.angles) {
      const name = this.#origin ?? freeName(file);
      const hold = this.holds && this.placer.describe(this.holds);
      saved = withPose(file, name, { angles: this.angles, setup: this.setup, hold, reach: this.reach }, this.#props());
      this.#origin = name;
    }
    const fresh = this.making ? `${this.making.name}.motion.json` : "my-poses.json";
    const out = { name: this.opened?.name ?? fresh, text: formatFile(this.#withShelfSetups(saved)) };
    this.openFile(out.text, out.name);
    return out;
  }

  /** Whether "Save file" writes something: the clip being made where it can be played, else an own pose or a file. */
  get savable(): boolean {
    return this.making ? this.made !== null : this.angles !== null || this.opened !== null;
  }

  // ---- clips made in the viewer

  /**
   * Start making a clip: a new one (`my_clip`, `my_clip_2`, …) without keys, or a clip of the open file, the library
   * or the examples by key, with its keys, shown on as made where it was shown. The one made before is dropped.
   */
  makeClip(from: string | null = null) {
    const at = from === null ? null : this.#fileOf(from);
    const example = from === null || from.includes("/") ? undefined : this.#examples.clips?.[from];
    const spec = from === null ? { keys: [] } : at ? at.file.file.clips?.[at.name] : example;
    if (!spec) throw new Error(`no clip ${from} in the file, the library or the examples`);
    const names = new Set(Object.values(this.clips).map((c) => c.name));
    const taken = (name: string) => names.has(name) || !!this.opened?.file.clips?.[name];
    // a clip of the library takes its poses along: the file it is saved into does not have them
    const poses =
      at && at.file !== this.opened
        ? this.#takenAlong(
            at.file.file,
            spec.keys.map((k) => k.pose),
          )
        : {};
    const shown = from !== null && this.clip === from;
    this.#record();
    [this.key, this.#keyPose, this.#from] = [null, null, from];
    this.#remake({ name: from === null ? unused(taken, "my_clip") : nameOf(from), clip: spec, poses });
    if (shown && this.made) this.#applyPose(this.madeKey, Math.min(this.time, this.made.duration));
  }

  /**
   * Stop making the clip: what was not saved is gone; where it was shown, the open file's clip of its name is, else
   * the clip it was started from.
   */
  endClip() {
    if (this.making) this.#record(); // what was not saved comes back with undo
    [this.key, this.#keyPose] = [null, null];
    this.#remake(null);
  }

  /**
   * The clip being made under another name: lowercase letters, digits and _, from a letter on; not that of another
   * clip of the open file, which saving would replace.
   */
  renameClip(name: string) {
    if (!this.making || !/^[a-z][a-z0-9_]*$/.test(name)) return;
    if (name !== this.making.name && this.opened?.file.clips?.[name]) return;
    this.#record();
    this.#remake({ ...this.making, name });
  }

  /**
   * Add the own pose, or else what is shown taken over as one, to the clip being made as a key at `time` (to 0.01 s;
   * a key at that time is replaced), with the hold it keeps (pins included) and its legs that reach. Its pose is made
   * for the clip and named after it (`<clip>_1`, …); one taken over from a key and not changed keeps that key's.
   * The first key puts the clip on the equipment on stage.
   */
  addKey(time: number) {
    const m = this.making;
    if (!m || !Number.isFinite(time)) return;
    this.#record();
    if (!this.angles) this.#takeOver();
    const kept = this.#keyPose;
    const same = kept && this.angles === kept.angles && this.#poseSpecs(m)[kept.pose] ? kept.pose : null;
    const name = same ?? this.#poseName(m);
    const key = keyOf(keyTime(time), name, this.#savedHold(), this.reach, this.#props());
    let next = withKey(m, key, same ? undefined : { name, spec: this.#posed() });
    if (!m.clip.keys.length) next = withSetup(next, this.setup);
    this.#keyPose = { pose: name, angles: this.angles! };
    this.key = next.clip.keys.indexOf(key);
    this.#remake(next);
  }

  /** Remove key `k` of the clip being made, and the pose made for it where no other key names it. */
  removeKey(k: number) {
    const m = this.making;
    if (!m?.clip.keys[k]) return;
    this.#record();
    this.#keepKey(m, withoutKey(m, k));
  }

  /** Move key `k` one place earlier (-1) or later (1): it changes places with its neighbour, the times stay. */
  moveKey(k: number, by: -1 | 1) {
    const m = this.making;
    if (!m?.clip.keys[k] || !m.clip.keys[k + by]) return;
    this.#record();
    this.key = this.key === k ? k + by : this.key === k + by ? k : this.key;
    this.#remake(movedKey(m, k, by));
  }

  /** Key `k` at another time (to 0.01 s), in its place in time; refused where another key is at that time. */
  setKeyTime(k: number, time: number) {
    const m = this.making;
    const moved = m?.clip.keys[k] && Number.isFinite(time) ? timedKey(m, k, time) : null;
    if (!m || !moved) return;
    this.#record();
    this.#keepKey(m, moved.making, this.key === k ? moved.index : undefined);
  }

  /** Key `k` passed: the motion flows through it instead of stopping (not the first or last key). */
  setKeyPass(k: number, on: boolean) {
    const m = this.making;
    if (!m?.clip.keys[k]) return;
    this.#record();
    this.#remake(passedKey(m, k, on));
  }

  /**
   * Go to key `k` of the clip being made: its pose as the own pose, as written, kept by the key's hold and legs that
   * reach where the clip has them at its time (pins and the feet of the legs where they are in its frame). Where the
   * clip cannot be played, the pose stands on the floor.
   */
  goToKey(k: number) {
    if (this.angles && this.making?.clip.keys[k]) this.#record(); // the own pose it takes the place of
    this.#goToKey(k);
  }

  #goToKey(k: number) {
    const m = this.making;
    const key = m?.clip.keys[k];
    if (!m || !key) return;
    const poses = this.#poseSpecs(m);
    let angles: Angles;
    try {
      angles = spelled(this.rig, this.meta, based(poses, key.pose), `pose ${key.pose}`);
    } catch {
      return; // the problem line names it
    }
    this.key = k;
    this.playing = false;
    this.#showSetup(m.clip.setup && this.#setups.has(m.clip.setup) ? m.clip.setup : null);
    const made = this.made;
    if (made) {
      const f = Math.min(Math.round(key.time * FPS), made.frames.times.length - 1);
      const now = <T extends { time: number }>(list: T[]) => list.filter((h) => h.time <= key.time + 1e-6).at(-1);
      const [q, root] = [made.frames.rotations[f], made.frames.rootTranslation[f]];
      this.#keep(angles, now(made.frames.holds)?.hold ?? null, now(made.frames.reach)?.reach ?? [], q, root);
    } else {
      this.#keep(angles, null, [], null, [0, 0, 0]);
    }
    this.#origin = null;
    this.base = { angles: this.angles!, rootTranslation: this.rootTranslation, holds: this.holds, reach: this.reach };
    this.#showUse({ kind: "clip", name: this.madeKey! });
    this.#keyPose = { pose: key.pose, angles: this.angles! };
  }

  /**
   * Put the own pose into the chosen key, with the hold it keeps and its legs that reach; its time and pass stay. The
   * key's pose is changed where it is the clip's own (made for it, or the file's and named by no other clip), for
   * every key that names it; else the key gets a pose made for it.
   */
  putBack() {
    const m = this.making;
    const k = this.key;
    if (!m || k === null || !m.clip.keys[k] || !this.angles) return;
    this.#record();
    const was = m.clip.keys[k].pose;
    const name = this.#madeFor(m, was) ? was : this.#poseName(m);
    const key = keyOf(0, name, this.#savedHold(), this.reach, this.#props());
    this.#keyPose = { pose: name, angles: this.angles };
    this.#remake(putBack(m, k, name, this.#posed(), key));
  }

  /** The limbs that reach at key `k` of the clip being made (thigh and upper arm joints), as the clip has them there. */
  keyReach(k: number): string[] {
    const key = this.making?.clip.keys[k];
    if (!key) return [];
    if (!this.made) return reachOf(key.reach, this.rig);
    return this.#at(this.made.frames.reach, key.time)?.reach ?? [];
  }

  /** Whether the limb of `joint` can reach at key `k`: the clip holds its place there (one anchor of a hand, heel and ball). */
  canKeyReach(k: number, joint: string): boolean {
    const key = this.making?.clip.keys[k];
    if (!key || !this.made) return false;
    try {
      reaching(this.rig, this.meta, [joint], this.#at(this.made.frames.holds, key.time)?.hold, "");
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Key `k` with the limb of `joint` reaching or not, as its own `reach` (it applies from the key on: the next key
   * keeps what it had where it would otherwise take the change). The own pose follows where the key is chosen.
   */
  setKeyReach(k: number, joint: string, on: boolean) {
    const m = this.making;
    if (!m?.clip.keys[k] || (on && !this.canKeyReach(k, joint))) return;
    const was = this.keyReach(k);
    const now = (on ? [...new Set([...was, joint])] : was.filter((j) => j !== joint)).sort(
      (a, b) => this.rig.index.get(a)! - this.rig.index.get(b)!,
    );
    if (now.join() === was.join()) return;
    this.#record();
    const keys = m.clip.keys.map((key, i) => {
      if (i === k) return { ...key, reach: legsSpec(now) };
      const after = i === k + 1 && key.reach === undefined ? this.keyReach(i) : null;
      return after && after.join() !== now.join() ? { ...key, reach: legsSpec(after) } : key;
    });
    this.#remake({ ...m, clip: { ...m.clip, keys } });
    if (this.key === k) this.#goToKey(k);
  }

  // The last of a timeline (`holds`, `reach`) that has begun by `time`.
  #at<T extends { time: number }>(list: T[], time: number): T | undefined {
    return list.filter((h) => h.time <= time + 1e-6).at(-1);
  }

  /** Whether the clip being made loops; its frames stay as they are. */
  setClipLoop(on: boolean) {
    if (!this.making) return;
    this.#record();
    this.making = withLoop(this.making, on);
    if (this.made) this.made = { ...this.made, loop: on };
  }

  /**
   * The clip being made, and the poses made for it, on the equipment of a setup or none (null). An own pose goes
   * with it and lets go of what it held on props that are gone.
   */
  setClipSetup(setup: string | null) {
    const m = this.making;
    if (!m) return;
    if (setup !== null && !this.#setups.has(setup)) throw new Error(`unknown setup ${setup}`);
    this.#record();
    if (this.angles) {
      this.#showSetup(setup);
      const props = new Set(this.#props().map((p) => p.id));
      const kept = (this.holds ?? []).filter(({ target: { prop } }) => !prop || prop === "floor" || props.has(prop));
      if (kept.length !== (this.holds ?? []).length) {
        this.holds = kept.length ? kept : null;
        this.reach = this.reach.filter((thigh) => this.canReach(thigh));
        this.#keepHolds();
        if (this.holds) this.#edit(this.angles);
        else this.ground();
      }
    }
    this.#remake(withSetup(m, setup));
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
      pose: this.pose && this.#refOf("pose", this.pose),
      clip: this.clip ? { name: this.#refOf("clip", this.clip), time: this.time } : null,
      setup: this.setup,
      ...(this.angles && this.holds?.length && { hold: this.placer.describe(this.holds) }),
      ...(this.angles && this.reach.length && { reach: this.reach }),
      ...(this.angles && {
        useFrom: this.useFrom && { ...this.useFrom, name: this.#refOf(this.useFrom.kind, this.useFrom.name) },
      }),
      angles: tidyAngles(this.angles ?? this.#currentAngles()),
      rootTranslation: this.angles ? this.rootTranslation : model.currentPose(this.#figure).rootTranslation,
      marks: this.marks,
      ...(this.opened && { file: { name: this.opened.name, motion: this.opened.file } }),
      ...(this.making && { making: { ...this.making, key: this.key } }),
    };
  }

  stateText(): string {
    return formatState(this.state());
  }

  /**
   * Rebuild a state copied from the debug tab; missing parts stay as they are. Resolves once shown: a clip of the
   * library or the open file first has its frames placed.
   */
  setState(s: Partial<DebugState>): Promise<void> {
    [this.#past, this.#future] = [[], []]; // a view rebuilt starts a history of its own
    const file = s.file;
    if (
      file &&
      (file.name !== this.opened?.name || JSON.stringify(file.motion) !== JSON.stringify(this.opened?.file))
    ) {
      this.openFile(JSON.stringify(file.motion), file.name); // first: the pose or clip shown may be the file's
    }
    if (s.making !== undefined) {
      // before the clip or own pose shown, which may be the one being made
      const { key = null, ...making } = s.making ?? {};
      [this.key, this.#keyPose, this.#from] = [key, null, null];
      this.#remake(s.making ? (making as Making) : null, false);
    }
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
    const clip = s.clip ? this.#keyOf("clip", s.clip.name) : null; // once the file and the clip being made are there
    return this.#whenPlaced(clip, () => this.#setRest(s, clip));
  }

  // The part of a state from the pose or clip shown on, once a clip's frames are placed.
  #setRest(s: Partial<DebugState>, clip: string | null) {
    if (s.clip || s.pose) this.playing = false;
    if (s.clip) this.#applyPose(clip, s.clip.time);
    else if (s.pose) this.#applyPose(null, 0, this.#keyOf("pose", s.pose));
    else if (s.angles) {
      // the pose or clip the own pose was taken over from
      this.useFrom = s.useFrom ? { ...s.useFrom, name: this.#keyOf(s.useFrom.kind, s.useFrom.name) } : null;
      const held = s.hold ? (this.placer.targets(s.hold).filter((h) => h.target !== "pin") as Held[]) : [];
      this.holds = held.length ? held : null;
      this.reach = this.holds ? (s.reach ?? []) : [];
      this.#origin = null;
      this.#applyCustom(s.angles, s.rootTranslation ?? [0, 0, 0]);
      this.#keepHolds();
      this.base = { angles: s.angles, rootTranslation: this.rootTranslation, holds: this.holds, reach: this.reach };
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

  // The clip being made set to `next` and played anew (`made`, or why not: `madeProblem`), on both figures; shown
  // anew where it was shown (with `reshow`).
  #remake(next: Making | null, reshow = true) {
    const shown = this.clip !== null && this.clip === this.madeKey;
    const was = this.making?.name;
    this.making = next;
    this.made = null;
    this.madeProblem = "";
    if (next && next.clip.keys.length >= 2) {
      try {
        const poses = this.#poseSpecs(next);
        const setups = { ...this.#shelfSetups, ...this.#examples.setups, ...this.opened?.file.setups };
        const named = resolved(
          this.rig,
          this.meta,
          poses,
          setups,
          next.clip.keys.map((key) => key.pose),
        );
        const motion: MotionFile = { poses: named, clips: { [next.name]: next.clip }, setups };
        this.made = played(this.rig, this.placer, this.meta, motion, next.name);
      } catch (problem) {
        this.madeProblem = (problem as Error).message;
      }
    }
    this.#setClips();
    if (!reshow || !shown) return;
    // the clip made, else the open file's of its name, else the one it was started from
    const clips = this.clips;
    const key = [this.madeKey, FILE + was, this.#from].find((k) => k !== null && k in clips);
    if (key) void this.#whenPlaced(key, () => this.#applyPose(key, Math.min(this.time, clips[key].duration)));
    else this.closeClip();
  }

  // `next` for the clip being made, the chosen key followed to its place (`index`, else the same key), or none.
  #keepKey(m: Making, next: Making, index?: number) {
    const chosen = this.key === null ? undefined : m.clip.keys[this.key];
    const at = index ?? (chosen ? next.clip.keys.indexOf(chosen) : -1);
    this.key = at >= 0 ? at : null;
    this.#remake(next);
  }

  // Each figure's clips by key: its GLB's, the library's and the open file's placed so far, and the clip being made.
  #setClips() {
    const joints = this.rig.joints.map((j) => j.name);
    for (const [v, figure] of Object.entries(this.#figures) as [Variant, model.Model][]) {
      const before = this.#madeClips[v];
      if (before) figure.mixer.uncacheClip(before);
      figure.clips = new Map([...this.#shipped[v]!, ...(this.#shelvedClips[v] ?? []), ...(this.#fileClips[v] ?? [])]);
      const made = this.made ? model.framesClip(figure, this.madeKey!, joints, this.made.frames) : undefined;
      if (made) figure.clips.set(made.name, made);
      this.#madeClips[v] = made;
    }
  }

  // An own pose from `angles`, kept by `hold` (the metadata's form; a pin where its anchor is in the frame `q` at
  // `root`) and the legs of `reach`, whose feet are pinned where they are in that frame; placed near `root`. Without
  // a hold it stands on the floor.
  #keep(angles: Angles, hold: Hold | null, reach: string[], q: THREE.Quaternion[] | null, root: Vec3) {
    const world = q && this.rig.world(q, root);
    const held = hold && world ? this.#heldIn(hold, world) : [];
    this.holds = held.length ? held : null;
    this.reach = this.holds ? reach.filter((thigh) => this.canReach(thigh)) : [];
    this.#applyCustom(angles, root);
    if (!this.holds || !world) {
      [this.#fixed, this.#legs] = [[], []];
      this.ground();
      return;
    }
    this.#fixed = this.placer.pinned(this.holds, this.reach, world);
    this.#legs = this.placer.legs(this.reach, this.#fixed, world);
    this.#edit(angles);
  }

  // A hold of the metadata as the own pose keeps it: a pin where its anchor is in `world`.
  #heldIn(hold: Hold, world: ReturnType<Rig["world"]>): Held[] {
    return this.placer.targets(hold).map(({ anchor, target }) => ({
      anchor,
      target: target === "pin" ? toTarget("point", this.placer.at(anchor, world)) : target,
    }));
  }

  // The poses a key of the clip being made may name: the examples', the open file's and those made for it.
  #poseSpecs(m: Making): Record<string, PoseSpec> {
    return { ...this.#examples.poses, ...this.opened?.file.poses, ...m.poses };
  }

  // The own pose's hold as the debug state keeps it, null without.
  #savedHold() {
    return this.holds && this.placer.describe(this.holds);
  }

  // The own pose as a pose made for a clip: its angles on its setup; its hold and legs that reach go on the key.
  #posed(): PoseSpec {
    return poseOf({ angles: this.angles!, setup: this.setup, hold: null, reach: [] }, []);
  }

  // A name for a pose made for the clip: `<clip>_1`, … that no pose of the examples, the file or the clip has.
  #poseName(m: Making): string {
    const taken = (name: string) =>
      !!(
        m.poses[name] ??
        this.opened?.file.poses?.[name] ??
        this.#examples.poses?.[name] ??
        this.meta.poses[name] ??
        (this.library.some((s) => !!s.opened && name in s.opened.poses) || undefined)
      );
    return unused(taken, m.name, true);
  }

  // Whether a pose of the clip being made is its own to change: made for it, or the file's, no example's and named by
  // no other clip of the file.
  #madeFor(m: Making, pose: string): boolean {
    if (m.poses[pose]) return true;
    const file = this.opened?.file;
    if (!file?.poses?.[pose] || this.#examples.poses?.[pose] || this.meta.poses[pose]) return false;
    const clips = Object.entries(file.clips ?? {}).filter(([name]) => name !== m.name);
    return !clips.some(([, clip]) => clip.keys.some((key) => key.pose === pose));
  }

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

  // `then` once the clip of `key` can play: at once, else when its frames are placed, `loading` showing how far.
  // A pick meanwhile drops the placing; a clip whose frames cannot be placed is named in `failed`.
  #whenPlaced(key: string | null, then: () => void): Promise<void> {
    if (this.#pending && this.#pending.clip === key) {
      this.#pending.then = then; // asked for again: the placing goes on, and this follows it
      return this.#pending.done;
    }
    this.#drop();
    const unplaced = key === null ? null : this.#unplaced(key);
    if (!unplaced) {
      then();
      return Promise.resolve();
    }
    const { file, clip } = unplaced;
    const loader = (this.#loader = new AbortController());
    this.loading = { clip: key!, done: 0 };
    const progress = (done: number) => {
      if (!loader.signal.aborted) this.loading = { clip: key!, done };
    };
    const ended = () => {
      if (loader.signal.aborted) return false;
      [this.#loader, this.loading, this.#pending] = [null, null, null];
      return true;
    };
    const pending = { clip: key!, then, done: Promise.resolve() };
    pending.done = file.load(clip.name, progress, loader.signal).then(
      () => {
        if (!ended()) return;
        this.#onFigures(file, clip, key!);
        pending.then();
      },
      (problem: unknown) => {
        if (!ended()) return;
        this.failed = { ...this.failed, clips: { ...this.failed.clips, [key!]: (problem as Error).message } };
      },
    );
    this.#pending = pending;
    return pending.done;
  }

  // The clip of a key, where it is the open file's or the library's and not yet placed.
  #unplaced(key: string): { file: Opened; clip: Clip & { frames: Played } } | null {
    const at = this.#fileOf(key);
    const clip = at?.file.clips.find((c) => c.name === at.name);
    return at && clip && !at.file.loaded(at.name) ? { file: at.file, clip } : null;
  }

  // A clip of the open file or the library, its frames placed, on both figures under its key.
  #onFigures(file: Opened, clip: Clip & { frames: Played }, key: string) {
    const joints = this.rig.joints.map((j) => j.name);
    const into = file === this.opened ? this.#fileClips : this.#shelvedClips;
    for (const [v, figure] of Object.entries(this.#figures) as [Variant, model.Model][]) {
      (into[v] ??= new Map()).set(key, model.framesClip(figure, key, joints, clip.frames));
    }
    this.#setClips();
  }

  // The placing under way stopped, and a pose stepped to that waits.
  #drop() {
    clearTimeout(this.#pick);
    this.placing = null;
    this.#loader?.abort();
    [this.#loader, this.loading, this.#pending] = [null, null, null];
  }

  // Whether a pose can be placed: one of the library or the open file is placed when first read, and why it cannot
  // goes into `failed`. An unknown key passes, for `#applyPose` to refuse.
  #placeable(pose: string): boolean {
    try {
      void this.poses[pose];
      return true;
    } catch (problem) {
      this.failed = { ...this.failed, poses: { ...this.failed.poses, [pose]: (problem as Error).message } };
      return false;
    }
  }

  // The file a key's pose or clip comes from, the open one or one of the library, and its name there; null for an
  // example or the clip being made.
  #fileOf(key: string): { file: Opened; name: string } | null {
    if (key.startsWith(FILE)) return this.opened && { file: this.opened, name: key.slice(FILE.length) };
    if (!key.startsWith(LIBRARY)) return null;
    const cut = key.lastIndexOf("/");
    const file = this.library.find((s) => s.name === key.slice(LIBRARY.length, cut))?.opened;
    return file ? { file, name: key.slice(cut + 1) } : null;
  }

  // The key of a pose or clip as a state or `hmr.setPose` names it: a key, `examples/<name>`, or a name alone as
  // before keys, the clip being made's, else the open file's, the example's or the first library file's. One that
  // names none is given back, for the caller to refuse.
  #keyOf(kind: "pose" | "clip", ref: string): string {
    if (ref.startsWith(EXAMPLE)) return ref.slice(EXAMPLE.length);
    if (ref.includes("/")) return ref;
    const known: Record<string, unknown> = kind === "pose" ? this.poses : this.clips;
    const shelves = this.library.map((s) => `${LIBRARY}${s.name}/${ref}`);
    return [...(kind === "clip" ? [MAKING + ref] : []), FILE + ref, ref, ...shelves].find((key) => key in known) ?? ref;
  }

  // A key as a state writes it: an example as `examples/<name>` where its name alone would mean another.
  #refOf(kind: "pose" | "clip", key: string): string {
    return key.includes("/") || this.#keyOf(kind, key) === key ? key : EXAMPLE + key;
  }

  // A clip at a time, else a pose, else the rest pose, each by key.
  #applyPose(clip: string | null, time: number, pose: string | null = null) {
    if (pose && !this.poses[pose]) throw new Error(`unknown pose ${pose}`);
    this.clip = clip;
    this.time = time;
    this.pose = clip ? null : pose;
    this.angles = null;
    this.holds = null;
    this.reach = [];
    this.#setPose(clip, time, this.pose ? this.poses[this.pose] : null);
    this.#showSetup((clip ? this.clips[clip]?.setup : this.pose && this.poses[this.pose].setup) ?? null);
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

  // An edit of the own pose: placed by its holds, with the legs that reach bent to their feet (the turn and the bent
  // legs go into the angles, so that they describe what is shown), else with the root where it is (set down on the
  // floor after).
  #edit(angles: Angles) {
    if (!this.holds) return this.#applyCustom(angles, this.rootTranslation);
    const kept = this.placer.keep(angles, this.#fixed, this.#legs, this.rootTranslation);
    this.#applyCustom(kept.angles, kept.root);
  }

  // Local rotations and root translation where the holds put the figure for these angles (legs as they are).
  #placed(angles: Angles, placer = this.placer, steps?: number) {
    const solved = this.rig.solve(angles);
    const { turn, root } = placer.placement(solved, this.#fixed, { near: this.rootTranslation, steps });
    return { q: turned(solved, turn), root };
  }

  // What keeps the own pose: its holds with the feet of the legs that reach pinned where they are now.
  #keepHolds() {
    if (!this.holds || !this.angles) {
      [this.#fixed, this.#legs] = [[], []];
      return;
    }
    const world = this.rig.world(this.rig.solve(this.angles), this.rootTranslation);
    this.#fixed = this.placer.pinned(this.holds, this.reach, world);
    this.#legs = this.placer.legs(this.reach, this.#fixed, world);
  }

  // A target of `setHold` for an anchor, from where the figure is now.
  #target(anchor: Anchor, on: string): Target {
    const world = this.rig.world(this.rig.solve(this.angles!), this.rootTranslation);
    if (on === "floor") return toTarget("plane", new THREE.Vector3(), new THREE.Vector3(0, 1, 0), "floor");
    if (on === "pin") return toTarget("point", this.placer.at(anchor, world));
    const prop = this.#props().find((p) => p.id === on)!;
    const at = new THREE.Vector3(...prop.at);
    if (prop.kind === "cylinder") {
      const axis = new THREE.Vector3().setComponent("xyz".indexOf(prop.axis!), 1);
      return toTarget("line", at, axis, prop.id);
    }
    // the face of the box the anchor is nearest, measured by the box's own size: the point of the anchor, or the
    // middle of the joints of its region
    const joints = anchor.joint !== null ? [] : anchor.region.map((j) => world.position[j]);
    const near =
      anchor.joint !== null
        ? this.placer.at(anchor, world)
        : joints.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(joints.length);
    const away = near
      .sub(at)
      .toArray()
      .map((d, i) => d / prop.size![i]);
    const i = away.map(Math.abs).indexOf(Math.max(...away.map(Math.abs)));
    const normal = new THREE.Vector3().setComponent(i, Math.sign(away[i]) || 1);
    return toTarget("plane", at.addScaledVector(normal, prop.size![i] / 2), normal, prop.id);
  }

  // The props of the setup on stage: the opened file's, else the examples'.
  #props(): PropSpec[] {
    if (!this.setup) return [];
    return (
      this.opened?.setups[this.setup] ?? this.meta.setups[this.setup]?.props ?? this.#shelved.setups[this.setup] ?? []
    );
  }

  // A drag tries many poses: a placer that scans only the surface lying within 3 cm of its plane now.
  #lookAhead(): Holds {
    const world = this.rig.world(this.rig.solve(this.angles!), this.rootTranslation);
    const near = new Map<string, Skin>();
    for (const { anchor, target } of this.#fixed) {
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

  // Continue from what is shown as an own pose, with its holds and the legs that reach.
  #takeOver() {
    const shown = model.currentPose(this.#figure);
    const angles = tidyAngles(this.#currentAngles());
    const holds = this.#heldNow(shown);
    const reach = holds ? this.#reachNow() : [];
    this.#origin = this.pose?.startsWith(FILE) ? nameOf(this.pose) : null;
    this.#applyCustom(angles, shown.rootTranslation);
    this.holds = holds;
    this.reach = reach.filter((thigh) => this.canReach(thigh));
    this.#keepHolds();
    this.base = { angles, rootTranslation: shown.rootTranslation, holds, reach: this.reach };
  }

  // The legs of the pose or clip frame shown that bend to their held feet.
  #reachNow(): string[] {
    if (this.clip) {
      const at = this.#fileOf(this.clip);
      const mine = this.clip === this.madeKey ? this.made : at?.file.clips.find((c) => c.name === at.name);
      const timeline = mine ? mine.frames.reach : (this.#exampleReach.clips[this.clip] ?? []);
      return timeline.filter((r) => r.time <= this.time + 1e-6).at(-1)?.reach ?? [];
    }
    if (!this.pose) return [];
    const at = this.#fileOf(this.pose);
    return (at ? at.file.reach[at.name] : this.#exampleReach.poses[this.pose]) ?? [];
  }

  // A file of the library opened on top of the examples, or why it cannot be shown. Its poses and clips join the
  // examples under their keys (on the figures once placed), its setups the stage where no example or file before it
  // has one of their names.
  #shelve(name: string, text: string): Shelf {
    let opened: Opened;
    try {
      opened = open(this.rig, this.placer, this.meta, this.#examples, parsed(text), name);
    } catch (problem) {
      return { name, opened: null, problem: (problem as Error).message };
    }
    const s = this.#shelved;
    const at = `${LIBRARY}${name}/`;
    for (const pose of Object.keys(opened.poses)) {
      Object.defineProperty(s.poses, at + pose, { enumerable: true, get: () => opened.poses[pose] }); // placed when read
    }
    for (const clip of opened.clips) s.clips[at + clip.name] = clip; // its frames placed when first played
    const stage = this.#figure.scene.parent;
    for (const [setup, props] of Object.entries(opened.setups)) {
      if (this.#loadedSetups.has(setup)) continue;
      s.setups[setup] = props;
      const group = model.propsOf(setup, props);
      stage?.add(group);
      this.#loadedSetups.set(setup, group);
      this.#setups.set(setup, group);
    }
    return { name, opened, problem: "" };
  }

  // The library's setups as a motion file writes them.
  get #shelfSetups(): Record<string, { props: PropSpec[] }> {
    return Object.fromEntries(Object.entries(this.#shelved.setups).map(([name, props]) => [name, { props }]));
  }

  // The poses `names` of a file of the library, as a clip made from one of its clips takes them along: `base`
  // filled in, every joint by its own name. Those it does not have are the examples'.
  #takenAlong(file: MotionFile, names: string[]): Record<string, PoseSpec> {
    const own = names.filter((name) => file.poses?.[name]); // the file's, where it names an example's too
    const setups = { ...this.#shelfSetups, ...this.#examples.setups, ...file.setups };
    return resolved(this.rig, this.meta, { ...this.#examples.poses, ...file.poses }, setups, own);
  }

  // `file` with the library's setups its poses and clips stand on, which a file saved would otherwise only name.
  #withShelfSetups(file: MotionFile): MotionFile {
    const named = [...Object.values(file.poses ?? {}), ...Object.values(file.clips ?? {})].map((e) => e.setup);
    const missing = [...new Set(named)].filter(
      (s): s is string => !!s && !file.setups?.[s] && !this.#examples.setups?.[s] && !!this.#shelved.setups[s],
    );
    if (!missing.length) return file;
    const added = Object.fromEntries(missing.map((s) => [s, { props: this.#shelved.setups[s] }]));
    return { ...file, setups: { ...file.setups, ...added } };
  }

  // A file opened, or none: its clips go on the figures, its setups on stage, the clip being made is played on top
  // of it, and what is shown is shown anew.
  #open(opened: Opened | null) {
    this.#drop();
    this.failed = { poses: {}, clips: {} }; // a file opened anew is tried anew
    for (const pose of this.#seen) if (pose.startsWith(FILE)) this.#seen.delete(pose); // placed anew when shown
    for (const [v, figure] of Object.entries(this.#figures) as [Variant, model.Model][]) {
      const joints = this.rig.joints.map((j) => j.name);
      const clips = (opened?.clips ?? [])
        .filter((c) => opened!.loaded(c.name)) // the others once their frames are placed (#whenPlaced)
        .map((c) => [FILE + c.name, model.framesClip(figure, FILE + c.name, joints, c.frames)] as const);
      this.#fileClips[v] = new Map(clips);
    }
    const stage = this.#figure.scene.parent;
    for (const name of Object.keys(this.opened?.setups ?? {})) {
      const group = this.#setups.get(name);
      group?.removeFromParent();
      this.#setups.delete(name);
    }
    model.showSetup(this.#loadedSetups, null); // one the file replaces stays hidden
    for (const [name, group] of this.#loadedSetups) this.#setups.set(name, group); // the examples' back
    for (const [name, props] of Object.entries(opened?.setups ?? {})) {
      const group = model.propsOf(name, props);
      stage?.add(group);
      this.#setups.set(name, group);
    }
    this.opened = opened;
    this.#remake(this.making, false);
    this.#reshow();
  }

  // What was shown, as the files now give it: a pose or clip by its key, or the pose the viewer starts in where it
  // is gone. An own pose stays, without the equipment and holds of a setup that is gone.
  #reshow() {
    if (this.angles) {
      const gone = this.setup && !this.#setups.has(this.setup);
      this.#showSetup(gone ? null : this.setup);
      if (gone) this.letGo();
      return;
    }
    const key = this.clip;
    const clip = key && this.clips[key];
    if (key && clip) {
      // a clip of the file opened anew has its frames placed anew; the figure stays as it was meanwhile
      const time = Math.min(this.time, clip.duration);
      if (this.#unplaced(key)) [this.clip, this.playing] = [null, false];
      void this.#whenPlaced(key, () => this.#applyPose(key, time));
    } else if (this.clip) this.closeClip();
    else this.#applyPose(null, 0, this.pose && this.poses[this.pose] ? this.pose : this.poses.stand ? "stand" : "rest");
  }

  // The holds of the pose or clip frame shown, pins at the places their anchors have in it; null without.
  #heldNow(shown: Pose): Held[] | null {
    const hold = this.clip
      ? this.clips[this.clip]?.holds?.filter((h) => h.time <= this.time + 1e-6).at(-1)?.hold
      : this.pose && this.poses[this.pose].hold;
    if (!hold) return null;
    return this.#heldIn(hold, this.rig.world(fromRotations(this.rig, shown.rotations), shown.rootTranslation));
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
    wireStage(this.canvas, {
      act: (action, byKey) => this.navigate(action, byKey),
      scrollUse: () => this.scrollUse,
      free: () => this.#drag === null,
    });
  }
}

// A motion file's text as JSON, or what keeps it from being read.
function parsed(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch (problem) {
    throw new Error(`not JSON: ${(problem as Error).message}`);
  }
}

// The legs of the examples that reach: by pose, and by clip as a timeline (a key's own, else its pose's, else the
// one before), as `playClip` reads them.
function reachOfExamples(rig: Rig, motion: MotionFile) {
  const poses = Object.fromEntries(
    Object.entries(motion.poses ?? {}).map(([name, spec]) => [name, reachOf(spec.reach, rig)]),
  );
  const clips = Object.fromEntries(
    Object.entries(motion.clips ?? {}).map(([name, clip]) => {
      const timeline: { time: number; reach: string[] }[] = [];
      let now: string[] = [];
      for (const key of clip.keys) {
        const legs = key.reach ?? motion.poses?.[key.pose]?.reach;
        if (legs) now = reachOf(legs, rig);
        if (timeline.at(-1)?.reach.join() !== now.join()) timeline.push({ time: key.time, reach: now });
      }
      return [name, timeline];
    }),
  );
  return { poses, clips };
}

// A record under keys with `prefix` before each name, reading only what is asked for.
function prefixed<T>(prefix: string, record: Record<string, T>): Record<string, T> {
  const name = (key: string | symbol) =>
    typeof key === "string" && key.startsWith(prefix) && Object.hasOwn(record, key.slice(prefix.length))
      ? key.slice(prefix.length)
      : null;
  return new Proxy({} as Record<string, T>, {
    get: (_, key) => {
      const n = name(key);
      return n === null ? undefined : record[n];
    },
    has: (_, key) => name(key) !== null,
    ownKeys: () => Object.keys(record).map((n) => prefix + n),
    getOwnPropertyDescriptor: (_, key) => {
      const n = name(key);
      return n === null ? undefined : { enumerable: true, configurable: true, get: () => record[n] };
    },
  });
}

// Records read as one, a later one's name in place of an earlier one's, reading only what is asked for: the poses of
// the library and the open file are placed when first read.
function layered<T>(...records: (Record<string, T> | undefined)[]): Record<string, T> {
  const holder = (name: string | symbol) => {
    if (typeof name !== "string") return undefined;
    for (let i = records.length - 1; i >= 0; i--) if (records[i] && Object.hasOwn(records[i]!, name)) return records[i];
    return undefined;
  };
  return new Proxy({} as Record<string, T>, {
    get: (_, name) => holder(name)?.[name as string],
    has: (_, name) => holder(name) !== undefined,
    ownKeys: () => [...new Set(records.flatMap((r) => (r ? Object.keys(r) : [])))],
    getOwnPropertyDescriptor: (_, name) => {
      const r = holder(name);
      return r && { enumerable: true, configurable: true, get: () => r[name as string] };
    },
  });
}
