import * as THREE from "three";
import { type Body, type BodyId, bodiesIn, changeBody, startBody, viewBeside } from "./bodies";
import { type DebugState, type Mark, type SetupProps, type UseSource, nameOf, poseSpec, tidyAngles } from "./debug";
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
import { FPS, type Played, reachOf } from "./engine/keys";
import type { LetGoRefused, Making } from "./engine/making";
import type {
  Clip,
  Hold,
  Lang,
  Meta,
  Mode,
  MotionFile,
  Patch,
  Pose,
  PropSpec,
  Use,
  Variant,
  Vec3,
  ViewSpec,
} from "./engine/meta";
import * as model from "./engine/model";
import type { Opened } from "./engine/motionfile";
import type { Theme } from "./engine/backdrop";
import { bandsOf, placeBands } from "./engine/bands";
import { type Guide, type Segment, centreOfMass, createGuide, guideTop, segmentsOf } from "./engine/mass";
import { placeRings, ringGrip, ringHold, ringsOf } from "./engine/rings";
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
import { type CameraState, createView, type View } from "./engine/view";
import * as look from "./look";
import { paintedCells, patchPick, surfaceCells, toggleCells } from "./selection";
import { DebugStates } from "./state/debug";
import { MotionFiles, type Origin, type Shelf } from "./state/files";
import { ClipMaker } from "./state/making.svelte";
import { EXAMPLE, FILE, LIBRARY } from "./state/names";
import type { Side } from "./state/side";
import { History, type Snapshot } from "./state/undo";

export type { Origin, Shelf };

const MODES: Mode[] = ["normal", "xray", "isolate"];
/** The model of each pane of the comparison: the full one on the left (or on top), the lighter one beside it. */
const PANES: Variant[] = ["full", "lite"];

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
  /** A clip of the library or the open file whose frames are being placed, and the share done (0 to 1). */
  loading = $state.raw<{ clip: string; done: number } | null>(null);
  /** Poses and clips of the library or the open file that cannot be placed, with the runtime's message, by key. */
  failed = $state.raw<{ poses: Record<string, string>; clips: Record<string, string> }>({ poses: {}, clips: {} });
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
  partnerLacks = $state(false);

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
  /** The body shown, and those there are files of (bodies.ts). */
  readonly body: BodyId;
  readonly bodies: BodyId[];
  readonly rig: Rig;
  readonly stretch: Stretch;
  readonly placer: Holds;
  readonly handles: Handle[];
  readonly canvas: HTMLCanvasElement;
  #files: Partial<Record<Variant, string>>;
  #figures: Partial<Record<Variant, model.Model>>;
  #figure: model.Model;
  #segments: Segment[]; // the metadata's `masses`, for the centre of mass
  #guides = new Map<Variant, Guide>(); // the mark and plumb line on each figure, while the option is on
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
  #exampleReach: { poses: Record<string, string[]>; clips: Record<string, { time: number; reach: string[] }[]> };
  #shipped: Partial<Record<Variant, Map<string, THREE.AnimationClip>>>; // each figure's clips from its GLB
  #fixed: Held[] = []; // the own pose's holds with the feet of the legs that reach pinned (Holds.pinned)
  #legs: Leg[] = [];
  #origin: string | null = null; // the pose of the opened file the own pose was taken over from
  #fileClips: Partial<Record<Variant, Map<string, THREE.AnimationClip>>> = {}; // the open file's clips on each figure
  #loader: AbortController | null = null; // the placing of a clip's frames under way
  #pending: { clip: string; then: () => void; done: Promise<void> } | null = null; // what follows it
  #shelvedClips: Partial<Record<Variant, Map<string, THREE.AnimationClip>>> = {}; // the library's clips on each figure
  #madeClips: Partial<Record<Variant, THREE.AnimationClip>> = {}; // the clip being made on each figure
  #pick: ReturnType<typeof setTimeout> | undefined; // a pose stepped to that waits for the stepping to pause
  #seen = new Set<string>(); // poses of the library or the open file placed once, which show at once from then on
  #loadedSetups: Map<string, THREE.Group>; // the examples' equipment, from its GLBs
  #history: History; // undo (state/undo.ts)
  #motion: MotionFiles; // the library and the open file (state/files.ts)
  #maker: ClipMaker; // the clip being made (state/making.svelte.ts)
  #debug: DebugStates; // the debug state (state/debug.ts)
  #base: string; // the folders of the models and of the library (Viewer.load)
  #shelf: string;
  #loadPartner: (body: BodyId) => Promise<Partner>; // the other body's viewer for the comparison of the sexes
  #partner: Partner | null = null;
  #ticket = 0; // the comparison of the sexes entered last: one that is left while loading lets its viewer go
  #followed: unknown[] = []; // the view the other body was last handed (#follow)
  #handing: Promise<void> | null = null; // a view being handed to the other body
  #again = false; // and whether this one changed meanwhile
  #camera = ""; // the camera as last taken from another viewer
  #hidden: THREE.Group[] = []; // the equipment an empty pane hid (#only)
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

  constructor(parts: {
    meta: Meta;
    /** The body of the metadata and those to choose from; without, the male one alone. */
    body?: Body;
    bodies?: Body[];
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
    /** The folders of the models and of the library, for the other body's viewer. */
    base?: string;
    shelf?: string;
    /** This is the other body's viewer in the comparison of the sexes, which the one it is compared with drives. */
    partner?: boolean;
    /** The other body's viewer for the comparison of the sexes; without, it is loaded from `base` on a canvas of its own. */
    openPartner?: (body: BodyId) => Promise<Partner>;
  }) {
    this.meta = parts.meta;
    this.body = parts.body?.id ?? "male";
    this.bodies = (parts.bodies ?? []).map((b) => b.id);
    this.canvas = parts.canvas;
    this.#base = parts.base ?? "./model/";
    this.#shelf = parts.shelf ?? "./library/";
    this.#loadPartner = parts.openPartner ?? ((body) => this.#openPartner(body));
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
    this.#segments = segmentsOf(this.meta, this.rig);
    this.stretch = new Stretch(this.meta, this.rig);
    this.placer = new Holds(this.meta, this.rig, parts.surface ?? ((anchor) => this.#skin(anchor)));
    this.handles = handles(this.rig);
    const side = this.#side(parts.motion ?? {});
    this.#exampleReach = reachOfExamples(this.rig, side.examples);
    this.#shipped = Object.fromEntries(Object.entries(parts.figures).map(([v, f]) => [v, new Map(f.clips)]));
    this.#history = new History({ snapshot: () => this.#snapshot(), restore: (s) => this.#restore(s) });
    this.#motion = new MotionFiles(this, side, parts.library ?? []);
    this.#maker = new ClipMaker(this, side);
    this.#debug = new DebugStates(this, side);
    this.#setClips();
    this.#surfaceOf = surfaceCells(this.meta);
    this.#structureOf = new Map(this.meta.structures.map((s) => [s.cell, s.id]));
    this.#patchOf = new Map((this.meta.patches ?? []).map((p) => [p.cell, p]));
    this.layers = Object.fromEntries(this.meta.layers.map((l) => [l.id, true]));
    this.#applyLook();
    this.#unwatch = look.watchSystemTheme(() => this.#applyLook());
    this.setMode("normal");
    this.#applyPose(null, 0, this.meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
    document.documentElement.lang = this.lang;
    const tab = parts.partner ? this.tab : startTab(); // the Joints tab would take over the pose it is handed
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

  // the motion files and the clip being made: state/files.ts and state/making.svelte.ts

  get library(): Shelf[] {
    return this.#motion.library;
  }

  get poses(): Record<string, Pose> {
    return this.#motion.poses;
  }

  get clips(): Record<string, Clip> {
    return this.#motion.clips;
  }

  get origins(): Origin[] {
    return this.#motion.origins;
  }

  get setupNames(): string[] {
    return this.#motion.setupNames;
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
    for (const figure of Object.values(this.#figures)) model.setMode(figure, mode, opacity);
    this.#repaint();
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
    this.partnerLacks = false;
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
    partner.viewer.start({ listen: false });
    this.#follow(partner);
    await this.#handing;
    this.partnerLoading = false;
    this.#view.state.dirty = true;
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

  // One model, or both: the full one is the reference of the pose then (grounding, taking over, holds).
  // Entering the comparison backs the camera off when a half would cut the figure, unless the caller sets the camera.
  #show(variant: Variant, compare: boolean, keepCamera = false) {
    const figure = this.#figures[variant];
    if (!figure) throw new Error(`no ${variant} model`);
    if (compare && !this.#figures.lite) throw new Error("no lighter model to compare with");
    if (compare && this.compareBodies) throw new Error("compare the two models or the two sexes, not both");
    if (variant === this.variant && compare === this.compare) return;
    const entering = compare && !this.compare;
    this.variant = variant;
    this.compare = compare;
    this.#figure = figure;
    this.#only(null);
    this.#view.split(compare || this.compareBodies);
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
    this.#placeEquipment();
    this.#placeGuides();
    // each pane draws its own figure, from the one camera: in the comparison of the models its model; in that of the
    // sexes this body's pane its figure and the other body's pane nothing, which the other body's viewer covers
    const own = this.ownPane;
    if (this.compare) this.#view.render((pane) => this.#only(PANES[pane]));
    else if (this.compareBodies) this.#view.render((pane) => this.#only(pane === own ? this.variant : "none"));
    else this.#view.render();
    if (this.compare || this.compareBodies) this.#only(null);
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
    if (!this.#placeable(pose)) return;
    if (this.editing && this.angles) this.#history.record(); // the own pose it takes the place of comes back with undo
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
    const key = clip && this.#motion.keyOf("clip", clip);
    return this.#whenPlaced(key, () => this.#applyPose(key, time ?? 0, pose && this.#motion.keyOf("pose", pose)));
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
    this.#history.record();
    this.holds = this.base.holds;
    this.reach = this.base.reach;
    this.#applyCustom(this.base.angles, this.base.rootTranslation);
    this.#keepHolds();
  }

  /** Give up the holds and set the figure down on the floor. */
  letGo() {
    this.#history.record();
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
    this.#history.record();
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
    this.#history.record();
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
    const hand = !!this.meta.anchors[name]?.along; // a ring holds a hand's place on a bar (engine/rings.ts)
    const props = this.#props().filter((p) =>
      p.kind === "band" ? false : p.kind === "ring" ? hand : point || p.kind === "box",
    ); // a band holds nothing (engine/bands.ts)
    return ["floor", ...(point ? ["pin"] : []), ...props.map((p) => p.id)];
  }

  setAngle(joint: string, dof: string, value: number) {
    this.#history.record(`angle ${joint} ${dof}`);
    const next = copyAngles(this.angles ?? {});
    (next[joint] ??= {})[dof] = value;
    this.#edit(next);
  }

  grip(handle: Handle): number {
    return gripOf(this.rig, this.angles ?? {}, handle.grip);
  }

  setGrip(handle: Handle, value: number) {
    this.#history.record(`grip ${handle.id}`);
    this.#edit(setGrip(this.rig, this.angles ?? {}, handle.grip, value));
  }

  /** Rotations back to what they were when the editing started. */
  resetAngles(rotations: DofRef[]) {
    if (!this.angles || !this.base) return;
    this.#history.record();
    this.#edit(restore(this.angles, this.base.angles, rotations));
    this.ground();
  }

  /**
   * Bring one axis of a handle's place (engine/position.ts) to `value` as far as its rotations allow, like a
   * drag on the figure. The other two axes aim at `from`. Not while the figure keeps its holds.
   */
  moveHandle(handle: Handle, from: Place, axis: Axis, value: number) {
    if (!this.angles || this.holds) return;
    this.#history.record(`move ${handle.id} ${axis}`);
    this.#applyCustom(
      moveAxis(this.rig, this.angles, this.rootTranslation, handle, from, axis, value),
      this.rootTranslation,
    );
  }

  /** One axis of a handle's place back to where it was when the editing started. */
  resetPlace(handle: Handle, axis: Axis) {
    if (!this.angles || !this.base || this.holds) return;
    this.#history.record();
    this.#applyCustom(
      moveBack(this.rig, this.angles, this.rootTranslation, handle, axis, this.base),
      this.rootTranslation,
    );
    this.ground();
  }

  /**
   * The view handed over from another body (bodies.ts): an own pose is placed anew, by its holds or on the floor. A pose,
   * clip or equipment this body has none of (another body's file or library) leaves the pose the viewer starts in, in
   * the rest of the view. Whether it shows the pose or clip the view names.
   */
  async takeView(view: Partial<DebugState>): Promise<boolean> {
    const lacks = !this.#has(view);
    const start = { pose: EXAMPLE + (this.meta.poses.stand ? "stand" : "rest"), clip: null, useFrom: null };
    try {
      await this.setState(lacks ? { ...view, ...start, hold: undefined, reach: undefined } : view);
    } catch {
      return false;
    }
    if (this.angles) {
      if (this.holds) this.#edit(this.angles);
      else this.ground();
    }
    return !lacks;
  }

  // Whether this body has the pose, the clip and the equipment of an own pose a view names.
  #has({ pose, clip, setup }: Partial<DebugState>): boolean {
    if (pose) return this.#motion.keyOf("pose", pose) in this.poses;
    if (clip) {
      const key = this.#motion.keyOf("clip", clip.name);
      return key in this.clips || this.#figure.clips.has(key); // the library's before their frames are placed
    }
    return !setup || this.#setups.has(setup);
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

  // ---- undo (state/undo.ts)

  undo(): boolean {
    return this.#history.undo();
  }

  redo(): boolean {
    return this.#history.redo();
  }

  // What an edit is about to change: the own pose, and the clip being made as the clip maker keeps it.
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
      ...this.#maker.snapshot(),
    };
  }

  // Back to a snapshot: the clip being made, then the own pose where there was one (what was shown otherwise stays).
  #restore(s: Snapshot) {
    this.#maker.restore(s, !s.angles);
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

  // ---- motion files (state/files.ts)

  openFile(text: string, name: string) {
    this.#motion.openFile(text, name);
  }

  closeFile() {
    this.#motion.closeFile();
  }

  saveFile(): { name: string; text: string } {
    return this.#motion.saveFile();
  }

  get savable(): boolean {
    return this.#motion.savable;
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
    this.#pickCell(this.#cellIn(variant, pane, clientX, clientY));
  }

  #cellIn(variant: Variant, pane: number, clientX: number, clientY: number): number | null {
    const { x, y, width, height } = this.#view.pixel(clientX, clientY, pane);
    const through = this.mode === "xray" && this.xrayPick;
    if (this.compare) this.#only(variant); // the picker draws the scene: only the figure it asks about
    try {
      return this.#pickers[variant]!.cell(this.#view.state.camera, x, y, width, height, through);
    } finally {
      if (this.compare) this.#only(null);
    }
  }

  #pickCell(cell: number | null) {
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

  // ---- checks

  skinnedPositions(layer: string, indices?: number[] | null) {
    return model.skinnedPositions(this.#figure, layer, indices);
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
        const duration = this.#duration();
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
  #side(examples: MotionFile): Side {
    return {
      examples,
      view: this.#view,
      record: (kind) => this.#history.record(kind),
      clearHistory: () => this.#history.clear(),
      origin: () => this.#origin,
      setOrigin: (name) => (this.#origin = name),
      takeOver: () => this.#takeOver(),
      applyCustom: (angles, rootTranslation) => this.#applyCustom(angles, rootTranslation),
      keep: (...args) => this.#keep(...args),
      keepHolds: () => this.#keepHolds(),
      putOn: (setup) => this.#putOn(setup),
      applyPose: (...args) => this.#applyPose(...args),
      whenPlaced: (key, then) => this.#whenPlaced(key, then),
      showSetup: (name) => this.#showSetup(name),
      hasSetup: (name) => this.#setups.has(name),
      showUse: (from) => this.#showUse(from),
      setClips: () => this.#setClips(),
      open: (opened) => this.#open(opened),
      addSetup: (name, props) => this.#addSetup(name, props),
      show: (...args) => this.#show(...args),
      hasModel: (variant) => !!this.#figures[variant],
      currentAngles: () => this.#currentAngles(),
      currentPose: () => model.currentPose(this.#figure),
      applyLook: () => this.#applyLook(),
      restretch: () => this.#restretch(),
      repaint: () => this.#repaint(),
      fileOf: (key) => this.#motion.fileOf(key),
      keyOf: (kind, ref) => this.#motion.keyOf(kind, ref),
      refOf: (kind, key) => this.#motion.refOf(kind, key),
      takenAlong: (file, names) => this.#motion.takenAlong(file, names),
      shelfSetups: () => this.#motion.shelfSetups,
      props: () => this.#props(),
      rebuildMaking: (making, key) => this.#maker.rebuild(making, key),
    };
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

  // The pose goes to every figure drawn: in the comparison both.
  #setPose(clip: string | null, time: number, pose: Pose | null) {
    for (const v of this.shown) model.setPose(this.#figures[v]!, clip, time, pose);
  }

  // Draw one figure only, none with its equipment ("none": the other body's pane), or (null) those that are on.
  #only(variant: Variant | "none" | null) {
    for (const [v, f] of Object.entries(this.#figures)) {
      f.scene.visible = variant === null ? this.compare || v === this.variant : v === variant;
    }
    if (variant === "none") {
      this.#hidden = [...this.#setups.values()].filter((group) => group.visible);
      for (const group of this.#hidden) group.visible = false;
    } else {
      for (const group of this.#hidden) group.visible = true;
      this.#hidden = [];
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
    const at = this.#motion.fileOf(key);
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

  // The rings of the setup on stage where the hands that hold them put them, else hanging (engine/rings.ts): the hold
  // of the clip at its time, of the pose, or of the own pose.
  #placeEquipment() {
    const group = this.setup ? this.#setups.get(this.setup) : null;
    const props = group ? this.#props() : [];
    if (!group || !props.some((p) => p.kind === "ring" || p.kind === "band")) return;
    const bones = this.#figure.boneByName;
    const world = (joint: string) => bones.get(joint)!.matrixWorld;
    placeBands(group, bandsOf(props, this.meta.anchors, world));
    const clip = this.clip ? this.clips[this.clip] : null;
    const hold = clip
      ? ringHold(clip.holds ?? [], props, this.time)
      : this.pose
        ? this.poses[this.pose].hold
        : this.holds && (this.placer.describe(this.holds) as Hold);
    placeRings(group, ringsOf(props, hold, this.meta.anchors, world));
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

  // The own pose on the equipment of `setup`, or none, letting go of what it held on props that are gone (a clip being
  // made put on other equipment); nothing without an own pose.
  #putOn(setup: string | null) {
    if (!this.angles) return;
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

  // A target of `setHold` for an anchor, from where the figure is now.
  #target(anchor: Anchor, on: string): Target {
    const world = this.rig.world(this.rig.solve(this.angles!), this.rootTranslation);
    if (on === "floor") return toTarget("plane", new THREE.Vector3(), new THREE.Vector3(0, 1, 0), "floor");
    if (on === "pin") return toTarget("point", this.placer.at(anchor, world));
    const prop = this.#props().find((p) => p.id === on)!;
    const at = new THREE.Vector3(...prop.at);
    if (prop.kind === "ring")
      return { ...toTarget("point", new THREE.Vector3(...ringGrip(prop)), null, prop.id), tilt: 0 };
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

  // The props of the setup on stage (state/files.ts).
  #props(): PropSpec[] {
    return this.#motion.props();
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
      const at = this.#motion.fileOf(this.clip);
      const mine = this.clip === this.madeKey ? this.made : at?.file.clips.find((c) => c.name === at.name);
      const timeline = mine ? mine.frames.reach : (this.#exampleReach.clips[this.clip] ?? []);
      return timeline.filter((r) => r.time <= this.time + 1e-6).at(-1)?.reach ?? [];
    }
    if (!this.pose) return [];
    const at = this.#motion.fileOf(this.pose);
    return (at ? at.file.reach[at.name] : this.#exampleReach.poses[this.pose]) ?? [];
  }

  // A setup of a library file on stage, where no example or file before it has its name; false where one has.
  #addSetup(name: string, props: PropSpec[]): boolean {
    if (this.#loadedSetups.has(name)) return false;
    const group = model.propsOf(name, props);
    this.#figure.scene.parent?.add(group);
    this.#loadedSetups.set(name, group);
    this.#setups.set(name, group);
    return true;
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
    this.#maker.replay();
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
    const { centre, ...scene } = this.scene;
    this.#view.setLook({ theme, ...scene });
    this.#applyCentre(centre === "on" && this.#segments.length > 0, theme);
  }

  // The guide of the centre of mass (engine/mass.ts) is on each figure while the option is on, and in the scene only
  // then.
  #applyCentre(on: boolean, theme: Theme) {
    for (const [variant, figure] of Object.entries(this.#figures) as [Variant, model.Model][]) {
      const guide = this.#guides.get(variant);
      if (on && !guide) {
        const made = createGuide();
        figure.scene.add(made.group);
        this.#guides.set(variant, made);
      } else if (!on && guide) {
        figure.scene.remove(guide.group);
        guide.dispose();
        this.#guides.delete(variant);
      }
      this.#guides.get(variant)?.setTheme(theme);
    }
  }

  // The guide at the centre of mass of what is shown: the poses of the figures are one, so it is found once.
  #placeGuides() {
    if (!this.#guides.size) return;
    const { rotations, rootTranslation } = model.currentPose(this.#figure);
    const world = this.rig.world(fromRotations(this.rig, rotations), rootTranslation);
    const centre = centreOfMass(this.#segments, world);
    const top = guideTop(world);
    for (const guide of this.#guides.values()) guide.place(centre, top);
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
    this.#followed = [];
    this.#partner?.viewer.dispose();
    this.#partner?.canvas.remove();
    this.#partner = null;
    this.compareBodies = false;
    this.partnerLoading = false;
    this.partnerLacks = false;
    this.#view.split(this.compare);
    this.#view.state.dirty = true;
  }

  // The other body's canvas over its pane, at the place and size of the pane in this canvas.
  #layOver(canvas: HTMLCanvasElement) {
    const pane = this.#view.panes()[1 - this.ownPane];
    const style = `left: ${pane.x}px; top: ${pane.y}px; width: ${pane.width}px; height: ${pane.height}px`;
    if (canvas.getAttribute("style") !== style) canvas.setAttribute("style", style);
  }

  // The other body after each frame this one draws: over its pane, with this camera at the clip's time, and handed
  // the view again where it changed (a state of its own is replaced where it changes: a reference says it).
  #follow(partner: Partner) {
    this.#layOver(partner.canvas);
    partner.viewer.setCamera(this.#view.camera());
    partner.viewer.follow(this.clip, this.time);
    const view: unknown[] = [
      this.variant,
      this.mode,
      this.opacity,
      this.xrayPick,
      this.theme,
      JSON.stringify(this.scene),
    ];
    view.push(JSON.stringify(this.layers), this.highlight, this.stretchShown, this.useShown, this.useFrom, this.roles);
    view.push(this.pose, this.clip, this.setup, this.angles, this.rootTranslation, this.holds, this.reach);
    if (view.length === this.#followed.length && view.every((v, i) => Object.is(v, this.#followed[i]))) return;
    this.#followed = view;
    void this.#hand();
  }

  // The other body takes this one's view, one handing at a time: a change meanwhile is handed on after it.
  async #hand() {
    const partner = this.#partner;
    if (!partner) return;
    if (this.#handing) {
      this.#again = true;
      return this.#handing;
    }
    const handing = (async () => {
      do {
        this.#again = false;
        const state = this.state();
        const shown = await partner.viewer.takeView(viewBeside(state));
        if (this.#partner === partner) this.partnerLacks = !shown;
      } while (this.#again && this.#partner === partner);
    })();
    this.#handing = handing;
    try {
      await handing;
    } finally {
      this.#handing = null;
    }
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
