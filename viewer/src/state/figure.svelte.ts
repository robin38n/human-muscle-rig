import * as THREE from "three";
import type { Body, BodyId } from "../bodies";
import { type DebugState, type UseSource, nameOf, tidyAngles } from "../debug";
import type { Theme } from "../engine/backdrop";
import { bandsOf, placeBands } from "../engine/bands";
import { FLOOR, type Anchor, type Held, type Skin, type Surface, type Target, Holds, toTarget } from "../engine/holds";
import { type Played, reachOf } from "../engine/keys";
import type { Making } from "../engine/making";
import { type Guide, type Segment, centreOfMass, createGuide, guideTop, segmentsOf } from "../engine/mass";
import type { Clip, Hold, Meta, Mode, MotionFile, Patch, Pose, PropSpec, Use, Variant, Vec3 } from "../engine/meta";
import * as model from "../engine/model";
import type { Opened } from "../engine/motionfile";
import { createPaletteTexture, paintPalette } from "../engine/palette";
import { type Picker, createPicker } from "../engine/pick";
import { type Angles, Rig, fromRotations, toRotations } from "../engine/rig";
import { placeRings, ringGrip, ringHold, ringsOf } from "../engine/rings";
import { type Role, type Roles, ROLES, roleColors } from "../engine/roles";
import { Stretch } from "../engine/stretch";
import { paintedCells, surfaceCells } from "../selection";
import { MotionFiles } from "./files";
import { EXAMPLE, FILE } from "./names";
import { OwnPose } from "./own.svelte";

/** The view chosen, as a figure is drawn in it: the same for both bodies in the comparison of the sexes. */
export interface Choices {
  readonly mode: Mode;
  /** The x-ray veil's opacity. */
  readonly opacity: number;
  readonly highlight: ReadonlySet<number>;
  readonly roles: Partial<Record<Role, Record<string, number>>>;
  readonly useShown: boolean;
  readonly stretchShown: boolean;
  readonly layers: Record<string, boolean>;
}

/** What the viewer a figure is shown in gives it. */
export interface FigureHooks {
  choices: Choices;
  /** Draw again: what is shown changed. */
  redraw(): void;
  /** The clip being made on this body, played on its models; none on the other body. */
  making?(): { made: (Clip & { frames: Played }) | null; madeKey: string | null; making: Making | null } | undefined;
  /** The own pose took the place of the pose or clip shown. */
  onOwn?(): void;
  /** A motion file opened or closed: on the figure and in the rest of the view. */
  open?(opened: Opened | null): void;
}

/** What a body's figure is built from: its metadata, its models and equipment, and its motion files. */
export interface FigureParts {
  meta: Meta;
  /** The body of the metadata; without, the male one. */
  body?: Body;
  files: Partial<Record<Variant, string>>;
  figures: Partial<Record<Variant, model.Model>>;
  setups: Map<string, THREE.Group>;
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
}

/** The model of each pane of the comparison of the models: the full one on the left (or on top), the lighter one beside it. */
export const PANES: Variant[] = ["full", "lite"];

const NONE = { made: null, madeKey: null, making: null };

/**
 * A figure (GLOSSARY.md): one body as the viewer shows it, from its own data (metadata, skeleton, examples, library):
 * posed by key or as an own pose, holding, on its equipment, coloured as the view chosen says, in one or both of its
 * models. The Viewer holds this body's; the comparison of the sexes another one beside it.
 */
export class Figure {
  /** The model drawn: the full one, or the lighter one (`meta.variants.lite`), which has the solid view only. */
  variant = $state<Variant>("full");
  /** Both models side by side, in one pose and one view (the full one is `variant` then); the solid view only. */
  compare = $state(false);
  /** Cells the pose shown stretches, while `stretchShown`, each with how far beyond the threshold (0 to 1). */
  stretched = $state.raw<ReadonlyMap<number, number>>(new Map());
  /** The pose or clip whose muscles in use are shown: the one shown, or the one an own pose was taken over from. */
  useFrom = $state.raw<UseSource | null>(null);

  clip = $state<string | null>(null);
  time = $state(0);
  pose = $state<string | null>(null);
  /** The equipment on stage: that of the clip or pose shown, and still there once the pose is taken over. */
  setup = $state<string | null>(null);

  /** The motion file opened on top of the examples: its poses and clips are shown with them. */
  opened = $state.raw<Opened | null>(null);
  /** A clip of the library or the open file whose frames are being placed, and the share done (0 to 1). */
  loading = $state.raw<{ clip: string; done: number } | null>(null);
  /** Poses and clips of the library or the open file that cannot be placed, with the runtime's message, by key. */
  failed = $state.raw<{ poses: Record<string, string>; clips: Record<string, string> }>({ poses: {}, clips: {} });

  readonly meta: Meta;
  /** The body shown, and those there are files of (bodies.ts). */
  readonly body: BodyId;
  readonly rig: Rig;
  readonly stretch: Stretch;
  readonly placer: Holds;
  /** The own pose (state/own.svelte.ts), shown when neither a pose of the files nor a clip is. */
  readonly own: OwnPose;
  files: Partial<Record<Variant, string>>;
  models: Partial<Record<Variant, model.Model>>;
  model: model.Model;
  #segments: Segment[]; // the metadata's `masses`, for the centre of mass
  #guides = new Map<Variant, Guide>(); // the mark and plumb line on each figure, while the option is on
  setups: Map<string, THREE.Group>;
  palette: THREE.DataTexture;
  veilPalette: THREE.DataTexture;
  surfaceOf: Map<number, number[]>;
  pickers: Partial<Record<Variant, Picker>>;
  structureOf: Map<number, string>;
  patchOf: Map<number, Patch>;
  #cells: Map<string, number> | undefined; // the last `screen` held handles or marks
  #skins = new Map<string, Skin>();
  #exampleReach: { poses: Record<string, string[]>; clips: Record<string, { time: number; reach: string[] }[]> };
  #shipped: Partial<Record<Variant, Map<string, THREE.AnimationClip>>>; // each figure's clips from its GLB
  #fileClips: Partial<Record<Variant, Map<string, THREE.AnimationClip>>> = {}; // the open file's clips on each figure
  #loader: AbortController | null = null; // the placing of a clip's frames under way
  #pending: { clip: string; then: () => void; done: Promise<void> } | null = null; // what follows it
  #shelvedClips: Partial<Record<Variant, Map<string, THREE.AnimationClip>>> = {}; // the library's clips on each figure
  #madeClips: Partial<Record<Variant, THREE.AnimationClip>> = {}; // a pose stepped to that waits for the stepping to pause
  seen = new Set<string>(); // poses of the library or the open file placed once, which show at once from then on
  loadedSetups: Map<string, THREE.Group>; // undo (state/undo.ts)
  motion: MotionFiles;

  // ---- interface

  readonly examples: MotionFile;
  #hooks: FigureHooks;
  #choices: Choices;

  constructor(parts: FigureParts, hooks: FigureHooks) {
    this.#hooks = hooks;
    this.#choices = hooks.choices;
    this.meta = parts.meta;
    this.body = parts.body?.id ?? "male";
    this.files = parts.files;
    this.models = parts.figures;
    this.variant = parts.start;
    this.model = parts.figures[parts.start]!;
    this.setups = parts.setups;
    this.loadedSetups = new Map(parts.setups);
    this.only(null);
    this.palette = parts.palette;
    this.veilPalette = parts.veilPalette;
    this.pickers = parts.pickers;
    this.rig = new Rig(this.meta);
    this.#segments = segmentsOf(this.meta, this.rig);
    this.stretch = new Stretch(this.meta, this.rig);
    this.placer = new Holds(this.meta, this.rig, parts.surface ?? ((anchor) => this.skin(anchor)));
    this.own = new OwnPose(this.rig, this.meta, this.placer, {
      show: (angles, rootTranslation) => this.#showOwn(angles, rootTranslation),
      lowest: () => model.lowestPoint(this.model),
    });
    this.examples = parts.motion ?? {};
    this.#exampleReach = reachOfExamples(this.rig, this.examples);
    this.#shipped = Object.fromEntries(Object.entries(parts.figures).map(([v, f]) => [v, new Map(f.clips)]));
    this.surfaceOf = surfaceCells(this.meta);
    this.structureOf = new Map(this.meta.structures.map((s) => [s.cell, s.id]));
    this.patchOf = new Map((this.meta.patches ?? []).map((p) => [p.cell, p]));
    const figure = this;
    const uses = {
      body: this.body,
      rig: this.rig,
      meta: this.meta,
      placer: this.placer,
      get opened() {
        return figure.opened;
      },
      get setup() {
        return figure.setup;
      },
      get making() {
        return figure.#making().making;
      },
      get made() {
        return figure.#making().made;
      },
      get madeKey() {
        return figure.#making().madeKey;
      },
      get angles() {
        return figure.own.angles;
      },
      get holds() {
        return figure.own.holds;
      },
      get reach() {
        return figure.own.reach;
      },
    };
    const calls = {
      examples: this.examples,
      own: this.own,
      open: (opened: Opened | null) => (hooks.open ? hooks.open(opened) : this.open(opened)),
      addSetup: (name: string, props: PropSpec[]) => this.addSetup(name, props),
    };
    this.motion = new MotionFiles(uses, calls, parts.library ?? []);
    this.setClips();
  }

  /** The poses by key: the metadata's, the library's and the open file's. */
  get poses(): Record<string, Pose> {
    return this.motion.poses;
  }

  /** The clips by key: the one being made, the open file's, the library's and the metadata's. */
  get clips(): Record<string, Clip> {
    return this.motion.clips;
  }

  #making() {
    return this.#hooks.making?.() ?? NONE;
  }

  /** The GLB of the model drawn. */
  get file(): string {
    return this.files[this.variant]!;
  }

  /** Whether the metadata and the files offer the lighter model. */
  get hasLite(): boolean {
    return !!this.models.lite;
  }

  /** The models the structure lists have to cover: those drawn. */
  get shown(): Variant[] {
    return this.compare ? PANES : [this.variant];
  }

  /** One model, or both side by side: the full one is the reference of the pose then (grounding, taking over, holds). */
  show(variant: Variant, compare: boolean) {
    this.variant = variant;
    this.compare = compare;
    this.model = this.models[variant]!;
    this.only(null);
    this.applyLayers();
    if (this.own.angles) this.own.reshow();
    else this.setPose(this.clip, this.time, this.pose ? this.poses[this.pose] : null);
  }

  /** The example data of `useFrom`; null where the metadata has none. */
  get use(): Use | null {
    const from = this.useFrom;
    if (!from) return null;
    const found = from.kind === "clip" ? this.clips[from.name] : this.poses[from.name];
    return found?.use ?? null;
  }

  /** Layers are the full model's; the lighter one is a single part. The comparison shows the full model whole, as the
   * lighter one shows it: without its cover. */
  applyLayers() {
    const layers = this.#choices.layers;
    const cover = new Set(this.meta.layers.filter((l) => l.cover).map((l) => l.id));
    const all = Object.fromEntries(Object.keys(layers).map((id) => [id, !cover.has(id)]));
    const covered = this.#covered();
    const shown = Object.fromEntries(Object.entries(layers).map(([id, on]) => [id, on && !covered.layers.has(id)]));
    const full = this.models.full!;
    model.setLayerVisibility(full, this.compare ? all : shown);
    model.setMode(full, this.#choices.mode, this.#choices.opacity, covered.cells.size > 0);
    this.#hooks.redraw();
  }

  // What a shown cover hides in the normal view of the full model (docs/INTEGRATION.md "Skin and fat"), so that
  // nothing comes through it as the figure moves: with the skin every other layer; with the fat the cells of the
  // structures whose fat (`coveredBy`) is all shown, and the patch cells on them.
  #covered(): { layers: Set<string>; cells: Set<number> } {
    const none = { layers: new Set<string>(), cells: new Set<number>() };
    if (this.#choices.mode !== "normal" || this.variant === "lite" || this.compare) return none;
    const cover = this.meta.layers.filter((l) => l.cover && this.#choices.layers[l.id]).map((l) => l.id);
    if (cover.includes("skin")) {
      return { layers: new Set(this.meta.layers.filter((l) => l.id !== "skin").map((l) => l.id)), cells: none.cells };
    }
    if (!cover.length) return none;
    const shown = new Set(this.meta.structures.filter((s) => cover.includes(s.layer)).map((s) => s.id));
    const hidden = new Set(
      this.meta.structures.filter((s) => s.coveredBy?.every((id) => shown.has(id))).map((s) => s.id),
    );
    const cells = new Set(this.meta.structures.filter((s) => hidden.has(s.id)).map((s) => s.cell));
    for (const p of this.meta.patches ?? []) if (hidden.has(p.covering)) cells.add(p.cell);
    return { layers: none.layers, cells };
  }

  // What the comparison keeps whole: the figure as posed and the equipment of its setup.
  bounds(): THREE.Box3 {
    const box = model.figureBox(this.model);
    const props = this.setup ? this.setups.get(this.setup) : null;
    return props ? box.union(new THREE.Box3().setFromObject(props)) : box;
  }

  /** The pose the viewer starts in, by key. */
  get startPose(): string {
    return EXAMPLE + (this.meta.poses.stand ? "stand" : "rest");
  }

  /** Whether this body has the pose, the clip and the equipment of an own pose that a view names. */
  has({ pose, clip, setup }: Partial<DebugState>): boolean {
    if (pose) return this.motion.keyOf("pose", pose) in this.poses;
    if (clip) {
      const key = this.motion.keyOf("clip", clip.name);
      return key in this.clips || this.model.clips.has(key); // the library's before their frames are placed
    }
    return !setup || this.setups.has(setup);
  }

  /** The cell a picker finds at a pixel of the model `variant` (`through`: soft tissue too, in X-ray). */
  cellIn(
    variant: Variant,
    camera: THREE.Camera,
    x: number,
    y: number,
    width: number,
    height: number,
    through: boolean,
  ) {
    if (this.compare) this.only(variant); // the picker draws the scene: only the figure it asks about
    try {
      return this.pickers[variant]!.cell(camera, x, y, width, height, through);
    } finally {
      if (this.compare) this.only(null);
    }
  }

  // ---- checks

  skinnedPositions(layer: string, indices?: number[] | null) {
    return model.skinnedPositions(this.model, layer, indices);
  }

  // Each figure's clips by key: its GLB's, the library's and the open file's placed so far, and the clip being made.
  setClips() {
    const joints = this.rig.joints.map((j) => j.name);
    for (const [v, figure] of Object.entries(this.models) as [Variant, model.Model][]) {
      const before = this.#madeClips[v];
      if (before) figure.mixer.uncacheClip(before);
      figure.clips = new Map([...this.#shipped[v]!, ...(this.#shelvedClips[v] ?? []), ...(this.#fileClips[v] ?? [])]);
      const { made: clip, madeKey } = this.#making();
      const made = clip ? model.framesClip(figure, madeKey!, joints, clip.frames) : undefined;
      if (made) figure.clips.set(made.name, made);
      this.#madeClips[v] = made;
    }
  }

  // The pose goes to every figure drawn: in the comparison both.
  setPose(clip: string | null, time: number, pose: Pose | null) {
    for (const v of this.shown) model.setPose(this.models[v]!, clip, time, pose);
  }

  /** Draw one model only, none and no equipment (`"none"`: another figure's pane), or (null) those that are on. */
  only(variant: Variant | "none" | null) {
    for (const [v, f] of Object.entries(this.models)) {
      f.scene.visible = variant === null ? this.compare || v === this.variant : v === variant;
    }
    for (const [id, group] of this.setups) group.visible = variant !== "none" && id === this.setup;
  }

  /**
   * Show what a view names: its clip at its time, else its pose, else its own pose with its holds, on its equipment.
   * `clip` is the clip's key; `applyPose` shows a pose or clip by key.
   */
  showNamed(
    view: Partial<DebugState>,
    clip: string | null,
    applyPose = (clip: string | null, time: number, pose?: string | null) => this.applyPose(clip, time, pose),
  ) {
    if (view.clip) applyPose(clip, view.clip.time);
    else if (view.pose) applyPose(null, 0, this.motion.keyOf("pose", view.pose));
    else if (view.angles) {
      // the pose or clip the own pose was taken over from
      this.useFrom = view.useFrom
        ? { ...view.useFrom, name: this.motion.keyOf(view.useFrom.kind, view.useFrom.name) }
        : null;
      const held = view.hold ? (this.placer.targets(view.hold).filter((h) => h.target !== "pin") as Held[]) : [];
      this.own.start(view.angles, view.rootTranslation ?? [0, 0, 0], { holds: held, reach: view.reach });
      if (view.setup !== undefined) this.showSetup(view.setup); // an own pose keeps the equipment it was made on
    }
  }

  /**
   * The pose a view names, as the other body in the comparison of the sexes takes it (state/other.svelte.ts): a clip of
   * the library has its frames placed first, an own pose is placed anew. Resolves whether it could.
   */
  async take(view: Partial<DebugState>): Promise<boolean> {
    try {
      const clip = view.clip ? this.motion.keyOf("clip", view.clip.name) : null;
      await this.whenPlaced(clip, () => this.showNamed(view, clip));
    } catch {
      return false;
    }
    this.own.place();
    this.restretch();
    this.repaint();
    return true;
  }

  /** The clip shown at the time of another figure that shows the clip of that name. */
  follow(clip: string | null, time: number) {
    if (!clip || !this.clip || nameOf(clip) !== nameOf(this.clip) || this.time === time) return;
    this.applyPose(this.clip, time);
  }

  /** Off the stage, its models, equipment and palettes let go: the other body as the comparison ends. */
  dispose() {
    this.applyCentre(false, "light");
    const groups = [
      ...Object.values(this.models).map((m) => m!.scene),
      ...this.loadedSetups.values(),
      ...this.setups.values(),
    ];
    for (const group of groups) {
      group.removeFromParent();
      group.traverse((o) => {
        const mesh = o as THREE.Mesh;
        mesh.geometry?.dispose();
        for (const m of [mesh.material ?? []].flat()) m.dispose();
      });
    }
    this.palette.dispose();
    this.veilPalette.dispose();
  }

  duration() {
    return this.model.clips.get(this.clip!)!.duration;
  }

  // `then` once the clip of `key` can play: at once, else when its frames are placed, `loading` showing how far.
  // A pick meanwhile drops the placing; a clip whose frames cannot be placed is named in `failed`.
  whenPlaced(key: string | null, then: () => void): Promise<void> {
    if (this.#pending && this.#pending.clip === key) {
      this.#pending.then = then; // asked for again: the placing goes on, and this follows it
      return this.#pending.done;
    }
    this.drop();
    const unplaced = key === null ? null : this.unplaced(key);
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
  unplaced(key: string): { file: Opened; clip: Clip & { frames: Played } } | null {
    const at = this.motion.fileOf(key);
    const clip = at?.file.clips.find((c) => c.name === at.name);
    return at && clip && !at.file.loaded(at.name) ? { file: at.file, clip } : null;
  }

  // A clip of the open file or the library, its frames placed, on both figures under its key.
  #onFigures(file: Opened, clip: Clip & { frames: Played }, key: string) {
    const joints = this.rig.joints.map((j) => j.name);
    const into = file === this.opened ? this.#fileClips : this.#shelvedClips;
    for (const [v, figure] of Object.entries(this.models) as [Variant, model.Model][]) {
      (into[v] ??= new Map()).set(key, model.framesClip(figure, key, joints, clip.frames));
    }
    this.setClips();
  }

  /** The placing of a clip's frames under way stopped. */
  drop() {
    this.#loader?.abort();
    [this.#loader, this.loading, this.#pending] = [null, null, null];
  }

  // Whether a pose can be placed: one of the library or the open file is placed when first read, and why it cannot
  // goes into `failed`. An unknown key passes, for `applyPose` to refuse.
  placeable(pose: string): boolean {
    try {
      void this.poses[pose];
      return true;
    } catch (problem) {
      this.failed = { ...this.failed, poses: { ...this.failed.poses, [pose]: (problem as Error).message } };
      return false;
    }
  }

  // A clip at a time, else a pose, else the rest pose, each by key.
  applyPose(clip: string | null, time: number, pose: string | null = null) {
    if (pose && !this.poses[pose]) throw new Error(`unknown pose ${pose}`);
    this.clip = clip;
    this.time = time;
    this.pose = clip ? null : pose;
    this.own.clear();
    this.setPose(clip, time, this.pose ? this.poses[this.pose] : null);
    this.showSetup((clip ? this.clips[clip]?.setup : this.pose && this.poses[this.pose].setup) ?? null);
    this.#hooks.redraw();
    this.restretch();
    this.showUse(clip ? { kind: "clip", name: clip } : this.pose ? { kind: "pose", name: this.pose } : null);
  }

  showSetup(name: string | null) {
    if (name && !this.setups.has(name)) throw new Error(`unknown setup ${name}`);
    this.setup = name;
    model.showSetup(this.setups, name);
  }

  // The rings of the setup on stage where the hands that hold them put them, else hanging (engine/rings.ts): the hold
  // of the clip at its time, of the pose, or of the own pose.
  placeEquipment() {
    const group = this.setup ? this.setups.get(this.setup) : null;
    const props = group ? this.props() : [];
    if (!group || !props.some((p) => p.kind === "ring" || p.kind === "band")) return;
    const bones = this.model.boneByName;
    const world = (joint: string) => bones.get(joint)!.matrixWorld;
    placeBands(group, bandsOf(props, this.meta.anchors, world));
    const clip = this.clip ? this.clips[this.clip] : null;
    const hold = clip
      ? ringHold(clip.holds ?? [], props, this.time)
      : this.pose
        ? this.poses[this.pose].hold
        : this.own.holds && (this.placer.describe(this.own.holds) as Hold);
    placeRings(group, ringsOf(props, hold, this.meta.anchors, world));
  }

  // The own pose on the figures drawn, in the place of the pose or clip shown.
  #showOwn(angles: Angles, rootTranslation: Vec3) {
    const rotations = toRotations(this.rig, this.rig.solve(angles));
    this.clip = null;
    this.pose = null;
    this.#hooks.onOwn?.();
    this.setPose(null, 0, { rotations, rootTranslation });
    this.#hooks.redraw();
    this.restretch();
  }

  // The own pose on the equipment of `setup`, or none, letting go of what it held on props that are gone (a clip being
  // made put on other equipment); nothing without an own pose.
  putOn(setup: string | null) {
    if (!this.own.angles) return;
    this.showSetup(setup);
    const props = new Set(this.props().map((p) => p.id));
    const kept = (this.own.holds ?? []).filter(({ target: { prop } }) => !prop || prop === "floor" || props.has(prop));
    if (kept.length !== (this.own.holds ?? []).length) this.own.hold(kept);
  }

  // A target of `setHold` for an anchor, from where the figure is now.
  target(anchor: Anchor, on: string): Target {
    const world = this.rig.world(this.rig.solve(this.own.angles!), this.own.rootTranslation);
    if (on === "floor") return toTarget("plane", new THREE.Vector3(), new THREE.Vector3(0, 1, 0), "floor");
    if (on === "pin") return toTarget("point", this.placer.at(anchor, world));
    const prop = this.props().find((p) => p.id === on)!;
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
  props(): PropSpec[] {
    return this.motion.props();
  }

  // The surface points an anchor rests with (engine/holds.ts `Surface`), from the figure in the rest pose; read once.
  skin(anchor: string): Skin {
    const key = `${this.variant}/${anchor}`;
    const known = this.#skins.get(key);
    if (known) return known;
    const spec = anchor === FLOOR ? null : this.placer.anchors.get(anchor)!;
    const region = new Set(spec?.region);
    const near = spec?.within ? spec.offset.clone().add(this.rig.joints[spec.joint!].position) : null;
    const skin = { positions: [] as number[], joints: [] as number[], weights: [] as number[] };
    const shown = model.currentPose(this.model);
    model.setPose(this.model, null, 0, null);
    for (const [id, { mesh, cover }] of Object.entries(this.model.layers)) {
      if (cover) continue; // the same contact surfaces as the pipeline, even when the cover is visible
      const bones = mesh.skeleton.bones.map((b) => this.rig.index.get(b.name)!);
      const { skinIndex, skinWeight } = mesh.geometry.attributes;
      model.skinnedPositions(this.model, id).forEach((p, i) => {
        const joints = [0, 1, 2, 3].map((k) => bones[skinIndex.getComponent(i, k)]);
        const weights = [0, 1, 2, 3].map((k) => skinWeight.getComponent(i, k));
        if (spec && weights.reduce((s, w, k) => s + (region.has(joints[k]) ? w : 0), 0) <= 0.5) return;
        if (near && near.distanceTo(new THREE.Vector3(...p)) >= spec!.within) return;
        skin.positions.push(...p);
        skin.joints.push(...joints);
        skin.weights.push(...weights);
      });
    }
    model.setPose(this.model, null, 0, shown);
    this.#skins.set(key, skin);
    return skin;
  }

  // Named angles of whatever is shown; the figure does not move.
  currentAngles(): Angles {
    return this.rig.anglesOf(fromRotations(this.rig, model.currentPose(this.model).rotations));
  }

  // Continue from what is shown as an own pose, with its holds and the legs that reach.
  takeOver() {
    const shown = model.currentPose(this.model);
    const holds = this.#heldNow(shown);
    this.own.start(tidyAngles(this.currentAngles()), shown.rootTranslation, {
      holds,
      reach: holds ? this.#reachNow() : [],
      origin: this.pose?.startsWith(FILE) ? nameOf(this.pose) : null,
    });
  }

  // The legs of the pose or clip frame shown that bend to their held feet.
  #reachNow(): string[] {
    if (this.clip) {
      const at = this.motion.fileOf(this.clip);
      const mine =
        this.clip === this.#making().madeKey ? this.#making().made : at?.file.clips.find((c) => c.name === at.name);
      const timeline = mine ? mine.frames.reach : (this.#exampleReach.clips[this.clip] ?? []);
      return timeline.filter((r) => r.time <= this.time + 1e-6).at(-1)?.reach ?? [];
    }
    if (!this.pose) return [];
    const at = this.motion.fileOf(this.pose);
    return (at ? at.file.reach[at.name] : this.#exampleReach.poses[this.pose]) ?? [];
  }

  // A setup of a library file on stage, where no example or file before it has its name; false where one has.
  addSetup(name: string, props: PropSpec[]): boolean {
    if (this.loadedSetups.has(name)) return false;
    const group = model.propsOf(name, props);
    this.model.scene.parent?.add(group);
    this.loadedSetups.set(name, group);
    this.setups.set(name, group);
    return true;
  }

  // A file opened, or none: its clips go on the figures, its setups on stage, the clip being made is played on top
  // of it, and what is shown is shown anew.
  open(opened: Opened | null) {
    this.drop();
    this.failed = { poses: {}, clips: {} }; // a file opened anew is tried anew
    for (const pose of this.seen) if (pose.startsWith(FILE)) this.seen.delete(pose); // placed anew when shown
    for (const [v, figure] of Object.entries(this.models) as [Variant, model.Model][]) {
      const joints = this.rig.joints.map((j) => j.name);
      const clips = (opened?.clips ?? [])
        .filter((c) => opened!.loaded(c.name)) // the others once their frames are placed (whenPlaced)
        .map((c) => [FILE + c.name, model.framesClip(figure, FILE + c.name, joints, c.frames)] as const);
      this.#fileClips[v] = new Map(clips);
    }
    const stage = this.model.scene.parent;
    for (const name of Object.keys(this.opened?.setups ?? {})) {
      const group = this.setups.get(name);
      group?.removeFromParent();
      this.setups.delete(name);
    }
    model.showSetup(this.loadedSetups, null); // one the file replaces stays hidden
    for (const [name, group] of this.loadedSetups) this.setups.set(name, group); // the examples' back
    for (const [name, props] of Object.entries(opened?.setups ?? {})) {
      const group = model.propsOf(name, props);
      stage?.add(group);
      this.setups.set(name, group);
    }
    this.opened = opened;
  }

  // The holds of the pose or clip frame shown, pins at the places their anchors have in it; null without.
  #heldNow(shown: Pose): Held[] | null {
    const hold = this.clip
      ? this.clips[this.clip]?.holds?.filter((h) => h.time <= this.time + 1e-6).at(-1)?.hold
      : this.pose && this.poses[this.pose].hold;
    if (!hold) return null;
    return this.own.heldIn(hold, this.rig.world(fromRotations(this.rig, shown.rotations), shown.rootTranslation));
  }

  // The cell of every structure by id.
  get cellOf(): Map<string, number> {
    return (this.#cells ??= new Map(this.meta.structures.map((x) => [x.id, x.cell])));
  }

  // A structure by its cell; a patch cell by what it covers and what shows through.
  cellName(cell: number): string {
    const patch = this.patchOf.get(cell);
    if (patch) return `patch ${cell}: ${patch.covering} over ${patch.deep.join(", ")}`;
    return this.structureOf.get(cell) ?? `cell ${cell}`;
  }

  // The guide of the centre of mass (engine/mass.ts) is on each figure while the option is on, and in the scene only
  // then.
  applyCentre(on: boolean, theme: Theme) {
    on &&= this.#segments.length > 0;
    for (const [variant, figure] of Object.entries(this.models) as [Variant, model.Model][]) {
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
  placeGuides() {
    if (!this.#guides.size) return;
    const { rotations, rootTranslation } = model.currentPose(this.model);
    const world = this.rig.world(fromRotations(this.rig, rotations), rootTranslation);
    const centre = centreOfMass(this.#segments, world);
    const top = guideTop(world);
    for (const guide of this.#guides.values()) guide.place(centre, top);
  }

  // The stretched structures of what is shown; repaints only when they change by more than a colour step.
  restretch() {
    const cells = this.#choices.stretchShown
      ? this.stretch.stretchedCells(fromRotations(this.rig, model.currentPose(this.model).rotations))
      : new Map<number, number>();
    const same = (c: number, t: number) => Math.abs((this.stretched.get(c) ?? -1) - t) < 0.004;
    if (cells.size === this.stretched.size && [...cells].every(([c, t]) => same(c, t))) return;
    this.stretched = cells;
    this.repaint();
  }

  // The muscles in use of a pose or clip; repaints only when it is another one and they are shown.
  showUse(from: UseSource | null) {
    if (from?.kind === this.useFrom?.kind && from?.name === this.useFrom?.name) return;
    this.useFrom = from;
    if (this.#choices.useShown) this.repaint();
  }

  repaint() {
    const highlight = paintedCells(this.#choices.highlight, this.#choices.mode, this.surfaceOf);
    const cellOf = this.cellOf;
    const use = this.#choices.useShown ? this.use : null;
    const roles: Roles = Object.fromEntries(
      ROLES.map((role) => {
        const cells = new Map<number, number>();
        // a covered muscle lights its cover too, at the highest intensity among those beneath it
        const add = (cell: number | undefined, t: number) => {
          if (cell === undefined) return;
          for (const c of paintedCells(new Set([cell]), this.#choices.mode, this.surfaceOf)) {
            cells.set(c, Math.max(t, cells.get(c) ?? 0));
          }
        };
        for (const [id, t] of Object.entries(this.#choices.roles[role] ?? {})) add(cellOf.get(id), t);
        if (role === "stretched") for (const [c, t] of this.stretched) add(c, t);
        else for (const [id, t] of Object.entries(use?.[role] ?? {})) add(cellOf.get(id), t);
        return [role, cells];
      }),
    );
    const colored = roleColors(roles);
    const solidOnly = this.#choices.mode !== "normal";
    const hidden = this.#covered().cells;
    paintPalette(this.palette, this.meta, { highlight, colored, roles, solidOnly, hidden });
    paintPalette(this.veilPalette, this.meta, { highlight, colored, roles, copyPatches: solidOnly });
    for (const v of this.shown) this.pickers[v]!.sync(this.palette); // the hidden model has no pick
    this.#hooks.redraw();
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

/**
 * A body's figure as the folder of the models has it, but its pickers, which need the stage: metadata, both models,
 * equipment, examples and library. `glb`: another GLB of its, for the model it belongs to, which it starts on.
 */
export async function loadFigure(
  base: string,
  shelf: string,
  body: Body,
  glb: string | null = null,
): Promise<Omit<FigureParts, "pickers">> {
  const res = await fetch(base + body.metadata);
  if (!res.ok) throw new Error(`metadata not found (${res.status})`);
  const meta: Meta = await res.json();
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette); // x-ray veil: same colours, never cut out
  const lite = meta.variants?.lite;
  const files: Partial<Record<Variant, string>> = { full: meta.files.glbMeshopt, lite: lite?.files.glbMeshopt };
  let start: Variant = "full";
  if (glb && /^[\w.-]+\.glb$/.test(glb)) {
    start = lite && Object.values(lite.files).includes(glb) ? "lite" : "full";
    files[start] = glb;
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
  const figures = Object.fromEntries(variants.map((v, i) => [v, loaded[i]]));
  return { meta, body, files, figures, setups, palette, veilPalette, start, motion, library: shelved };
}

/** A picker for each model of a figure, drawing the stage with the renderer. */
export function pickersOf(
  renderer: THREE.WebGLRenderer,
  stage: THREE.Scene,
  { meta, figures }: Pick<FigureParts, "meta" | "figures">,
): Partial<Record<Variant, Picker>> {
  return Object.fromEntries(Object.entries(figures).map(([v, m]) => [v, createPicker(renderer, stage, m!, meta)]));
}
