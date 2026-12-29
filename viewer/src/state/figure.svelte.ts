import * as THREE from "three";
import { fetchFile } from "../ahead";
import type { Body, BodyId } from "../bodies";
import { type DebugState, type UseSource, nameOf, poseSpec, tidyAngles } from "../debug";
import type { Theme } from "../engine/backdrop";
import { bandsOf, placeBands } from "../engine/bands";
import { differ, sided, useAt } from "../engine/effort";
import {
  FLOOR,
  type Anchor,
  type Held,
  type Skin,
  type Surface,
  type Target,
  Holds,
  halfOf,
  toTarget,
} from "../engine/holds";
import { type Played, reachOf } from "../engine/keys";
import type { Making } from "../engine/making";
import { type Guide, type Segment, centreOfMass, createGuide, guideTop, segmentsOf } from "../engine/mass";
import {
  type Clip,
  type Head,
  type Hold,
  type Meta,
  type Mode,
  type MotionFile,
  type Patch,
  type Pose,
  type PropSpec,
  type Structure,
  type Use,
  type Variant,
  type Vec3,
} from "../engine/meta";
import { Mirror } from "../engine/mirror";
import * as model from "../engine/model";
import type { Opened } from "../engine/motionfile";
import { cellsBox } from "../engine/navigate";
import { Extent, Outline } from "../engine/outline";
import { createPaletteTexture, paintPalette } from "../engine/palette";
import { Passage, type Posed } from "../engine/passage";
import { type Picker, createPicker } from "../engine/pick";
import { Materials, loadSetups, propsOf, showSetup } from "../engine/props";
import { Pulls } from "../engine/pulls";
import { type Angles, Rig, fromRotations, toRotations } from "../engine/rig";
import { placeRings, ringGrip, ringHold, ringsOf } from "../engine/rings";
import {
  CLEAR_WORK,
  LEAST_WORK,
  type Role,
  type Roles,
  ROLES,
  intensities,
  roleColors,
  workColor,
} from "../engine/roles";
import { Stretch } from "../engine/stretch";
import { type Worked, Course, Work, between } from "../engine/work";
import { paintedCells, surfaceCells } from "../selection";
import { MotionFiles, type Shelf, type Shelved, readLibrary } from "./files";
import type { Limb, Spot } from "./framing";
import { EXAMPLE, FILE, MAKING } from "./names";
import { OwnPose } from "./own.svelte";

/** The view chosen, as a figure is drawn in it: the same for both bodies in the comparison of the sexes. */
export interface Choices {
  readonly mode: Mode;
  /** The x-ray veil's opacity. */
  readonly opacity: number;
  readonly highlight: ReadonlySet<number>;
  /** Structures taken away, by cell; the full model's alone. */
  readonly hidden: ReadonlySet<number>;
  readonly roles: Partial<Record<Role, Record<string, number>>>;
  readonly useShown: boolean;
  /** The muscles in use as the pose or clip gives them, not as they are worked out. */
  readonly useGiven: boolean;
  readonly stretchShown: boolean;
  /** What covers deep muscles is glass; the full model's alone. */
  readonly deepShown: boolean;
  readonly otherSide: boolean;
  readonly layers: Record<string, boolean>;
  /** The full model's head, with its face or plain. */
  readonly head: Head;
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
  /** What is shown is about to be taken over as an own pose, which takes it as it is written, not its other side. */
  onTake?(): void;
  /** A motion file opened or closed: on the figure and in the rest of the view. */
  open?(opened: Opened | null): void;
  /** Keep what an edit of the own pose is about to change, for undo; the other body's is not edited. */
  record?(kind?: string): void;
  /** Whether the figure is posed by hand now, so that a pose or clip shown is taken over as an own pose. */
  editing?(): boolean;
  /** A picker for a model that joins it (`Later`), drawing the stage it is on. */
  picker?(model: model.Model): Picker;
  /** Something joined it. */
  joined?(): void;
}

/** What a figure stands without in its first picture, each in a file of its own: it joins the figure later (`bring`). */
export type Later = "face" | "lite" | "library";

/** What a body's figure is built from: its metadata, its models and equipment, and its motion files. */
export interface FigureParts {
  meta: Meta;
  /** The body of the metadata; without, the male one. */
  body?: Body;
  files: Partial<Record<Variant, string>>;
  figures: Partial<Record<Variant, model.Model>>;
  setups: Map<string, THREE.Group>;
  /** What the equipment is made of; without, all of it is plain. */
  materials?: Materials;
  palette: THREE.DataTexture;
  veilPalette: THREE.DataTexture;
  pickers: Partial<Record<Variant, Picker>>;
  start: Variant;
  /** The examples as a motion file (`meta.files.motion`). */
  motion?: MotionFile;
  /** The surface points the figure rests with on a plane; without, those of the full model as loaded. */
  surface?: Surface;
  /** The skin as some fifteen hundred points; without, some flesh round the joints. */
  outline?: Outline;
  /** The library's motion files, by name, as text. */
  library?: Shelved[];
  /** Loads what is not among these parts and has it join the figure; `progress` hears the share that is there (0 to 1). */
  later?: Partial<Record<Later, (figure: Figure, progress: (share: number) => void) => Promise<void>>>;
}

/** The model of each pane of the comparison of the models: the full one on the left (or on top), the lighter one beside it. */
export const PANES: Variant[] = ["full", "lite"];

const NONE = { made: null, madeKey: null, making: null };
const MOMENTS = 12; // of a clip, looked at for the room it takes
const MOMENT = 1 / 240; // seconds between two poses of a figure that moves, for how fast it does
const SEAM = 0.02; // metres a joint may be off at a clip's end from where it began, and the clip still run round
const BARE_LIMB = 0.08; // metres of flesh round a bone where there is no skin to measure
const CHANGE = 0.5; // the share of its way after which a figure has the equipment of its goal, not of its start
const THROUGH = 0.12; // what is left of a wall that hides the figure
const SLOW = 8; // ms: work that takes longer to work out rests between two moments of a drag
const REST = 3; // times as long as it took, in which the figure follows the hand alone
const STEP_PAUSE = 150; // ms without another step before a pose that takes long to place is placed (`later`)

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
  /** How hard each muscle works in what is shown, worked out while `useShown`; null without, or as the files give it. */
  worked = $state.raw<Worked | null>(null);
  /** The same over the whole of a clip shown, for what is said of it and does not change as it plays. */
  workedWhole = $state.raw<Worked | null>(null);
  /** The pose or clip whose muscles in use are shown: the one shown, or the one an own pose was taken over from. */
  useFrom = $state.raw<UseSource | null>(null);

  clip = $state<string | null>(null);
  time = $state(0);
  pose = $state<string | null>(null);
  /** The equipment on stage: that of the clip or pose shown, and still there once the pose is taken over. */
  setup = $state<string | null>(null);

  /** What it still stands without (`Later`): the share of it that is there (0 to 1), or why it cannot be loaded. */
  missing = $state.raw<Partial<Record<Later, { share: number; problem: string }>>>({});
  /** The library's motion files that are there (state/files.ts). */
  shelves = $state.raw<Shelf[]>([]);
  /** The motion file opened on top of the examples: its poses and clips are shown with them. */
  opened = $state.raw<Opened | null>(null);
  /** A clip of the library or the open file whose frames are being placed, and the share done (0 to 1). */
  loading = $state.raw<{ clip: string; done: number } | null>(null);
  /** A pose the keys stepped to that is placed once the stepping pauses (`later`); null while none waits. */
  placing = $state<string | null>(null);
  /** Poses and clips of the library or the open file that cannot be placed, with the runtime's message, by key. */
  failed = $state.raw<{ poses: Record<string, string>; clips: Record<string, string> }>({ poses: {}, clips: {} });

  readonly meta: Meta;
  /** The body shown, and those there are files of (bodies.ts). */
  readonly body: BodyId;
  readonly rig: Rig;
  readonly stretch: Stretch;
  readonly #mirror: Mirror;
  #painted: { use: Use | null; atWork: boolean } = { use: null, atWork: false }; // the muscles in use on the palettes
  #work: Work | null | undefined; // works out how hard the muscles work; null without the metadata for it
  #courses = new WeakMap<THREE.AnimationClip, Course>(); // the work over the clips looked at
  #rested = 0; // when the work of an own pose may be worked out again (performance.now())
  #again: ReturnType<typeof setTimeout> | undefined;
  #turning: Worked | null = null; // on the way to a pose: the work in the one before
  readonly placer: Holds;
  /** The own pose (state/own.svelte.ts), shown when neither a pose of the files nor a clip is. */
  readonly own: OwnPose;
  files: Partial<Record<Variant, string>>;
  models: Partial<Record<Variant, model.Model>>;
  model: model.Model;
  /** The skin as some fifteen hundred points (engine/outline.ts). */
  readonly outline: Outline;
  #bones: { joint: number; along: THREE.Vector3; thick: number }[] | undefined; // those of the limbs, at rest
  // while a figure is drawn on its way to its pose (`pass`): the way, when its first frame was drawn, the seconds of it
  // shown, and the equipment it leaves
  #passage: { way: Passage; begun: number | null; at: number; leaves: string | null } | null = null;
  #stands: Pose | null = null; // the figure's pose while its bones have one on the way there; null where they have it
  #extents = new Map<string, THREE.Vector3[]>(); // the room a clip takes, by its key and side
  #extent: THREE.Vector3[] | null = null; // and that a pose takes, until there is another one
  #clear = 1; // how much is seen of the equipment where it stands before the figure (`seenFrom`)
  #deep: ReadonlySet<number> | undefined; // the structures others lie on (model.deepCells)
  #segments: Segment[]; // the metadata's `masses`, for the centre of mass
  #guides = new Map<Variant, Guide>(); // the mark and plumb line on each figure, while the option is on
  setups: Map<string, THREE.Group>;
  palette: THREE.DataTexture;
  veilPalette: THREE.DataTexture;
  surfaceOf: Map<number, number[]>;
  pickers: Partial<Record<Variant, Picker>>;
  structureOf: Map<number, string>;
  patchOf: Map<number, Patch>;
  #cells: Map<string, number> | undefined;
  #skins = new Map<string, Skin>();
  #exampleReach: { poses: Record<string, string[]>; clips: Record<string, { time: number; reach: string[] }[]> };
  #loader: AbortController | null = null; // the placing of a clip's frames under way
  #pending: { clip: string; then: () => void; done: Promise<void> } | null = null; // what follows it
  #pick: ReturnType<typeof setTimeout> | undefined; // the pause before a pose stepped to is placed
  seen = new Set<string>(); // poses of the library or the open file placed once, which show at once from then on
  loadedSetups: Map<string, THREE.Group>; // the examples' and the library's, which a file's of their name hides
  readonly materials: Materials;
  motion: MotionFiles;
  readonly examples: MotionFile;
  #later: NonNullable<FigureParts["later"]>;
  #coming = new Map<Later, Promise<void>>(); // what was asked for of it, each once
  #hooks: FigureHooks;
  #choices: Choices;

  constructor(parts: FigureParts, hooks: FigureHooks) {
    this.#hooks = hooks;
    this.#choices = hooks.choices;
    this.meta = withEfforts(parts.meta, parts.motion);
    this.body = parts.body?.id ?? "male";
    this.files = parts.files;
    this.models = parts.figures;
    this.variant = parts.start;
    this.model = parts.figures[parts.start]!;
    this.setups = parts.setups;
    this.loadedSetups = new Map(parts.setups);
    this.materials = parts.materials ?? new Materials();
    this.only(null);
    this.palette = parts.palette;
    this.veilPalette = parts.veilPalette;
    this.pickers = parts.pickers;
    this.rig = new Rig(this.meta);
    this.outline = parts.outline ?? Outline.bare(this.meta);
    this.#segments = segmentsOf(this.meta, this.rig);
    this.stretch = new Stretch(this.meta, this.rig);
    this.#mirror = new Mirror(this.meta);
    this.placer = new Holds(this.meta, this.rig, parts.surface ?? ((anchor) => this.skin(anchor)));
    this.own = new OwnPose(this.rig, this.meta, this.placer, {
      show: (angles, rootTranslation) => this.#showOwn(angles, rootTranslation),
      lowest: () => this.#standing(() => model.lowestPoint(this.model)),
      record: (kind) => this.#hooks.record?.(kind),
      props: () => this.props(),
    });
    this.examples = parts.motion ?? {};
    this.#exampleReach = reachOfExamples(this.rig, this.examples);
    this.surfaceOf = surfaceCells(this.meta);
    this.structureOf = new Map(this.meta.structures.map((s) => [s.cell, s.id]));
    this.patchOf = new Map((this.meta.patches ?? []).map((p) => [p.cell, p]));
    const open = (opened: Opened | null) => (hooks.open ? hooks.open(opened) : this.open(opened));
    this.motion = new MotionFiles(this, { making: () => this.#making(), open }, parts.library ?? []);
    this.#later = parts.later ?? {};
    this.missing = Object.fromEntries(Object.keys(this.#later).map((part) => [part, { share: 0, problem: "" }]));
  }

  // ---- what joins it after its first picture

  /** Load what it stands without and have it join, once; what could not be loaded is tried again. Rejects where it cannot. */
  bring(part: Later): Promise<void> {
    const known = this.#coming.get(part);
    if (known || !this.missing[part]) return known ?? Promise.resolve();
    const stands = (share: number, problem = "") => (this.missing = { ...this.missing, [part]: { share, problem } });
    stands(0);
    let ended = false; // files of a try that failed may still arrive
    const progress = (share: number) => ended || stands(share);
    const coming = this.#later[part]!(this, progress).then(
      () => {
        const { [part]: _, ...others } = this.missing;
        this.missing = others;
        this.applyLayers();
        this.repaint();
        this.#hooks.joined?.();
      },
      (error: Error) => {
        ended = true;
        this.#coming.delete(part);
        stands(0, error.message);
        throw error;
      },
    );
    this.#coming.set(part, coming);
    return coming;
  }

  /** Bring all it stands without. Resolves once nothing more comes: each has joined, or `missing` says why it cannot. */
  async complete() {
    await Promise.allSettled((Object.keys(this.missing) as Later[]).map((part) => this.bring(part)));
  }

  /** Layers from a file beside its own on its full model. */
  addBeside(beside: model.Beside, parts: THREE.SkinnedMesh[]) {
    model.addBeside(this.models.full!, this.meta, beside, parts, this.palette, this.veilPalette);
    this.#deep = undefined;
  }

  /** The lighter model beside the full one, with the clips that were put on that. */
  addLite(lite: model.Model) {
    const { full } = this.models;
    for (const [key, clip] of full!.clips) if (!lite.clips.has(key)) lite.clips.set(key, clip);
    model.setMode(lite, "normal", this.#choices.opacity);
    this.models = { ...this.models, lite };
    this.pickers = { ...this.pickers, lite: this.#hooks.picker!(lite) };
    this.only(null);
    full!.scene.parent?.add(lite.scene);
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
    return !!this.files.lite;
  }

  /** The full model's head as drawn: the smooth one where the files have no face, or it is not there yet. */
  get head(): Head {
    return this.meta.face && !this.missing.face ? this.#choices.head : "plain";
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
    this.#reshow();
  }

  /** What is shown, on the side of the body chosen now, at the same time of its clip. */
  turnOver() {
    this.arrive();
    this.#reshow();
    this.showSetup(this.setup);
    this.restretch();
    this.repaint();
  }

  // What is shown put on the models again.
  #reshow() {
    if (this.own.angles) this.own.reshow();
    else this.setPose(this.clip, this.time, this.pose ? this.poses[this.pose] : null);
  }

  /** The muscles that `useFrom` uses, each at its hardest, on the side shown; null where nothing is said of them. */
  get use(): Use | null {
    const from = this.useFrom;
    const { use } = (from?.kind === "clip" ? this.clips[from.name] : from && this.poses[from.name]) ?? {};
    return use ? this.#onSide(use) : null;
  }

  /** Whether `useFrom` is a clip that says how hard its muscles work as it goes on: they show as hard as at its time. */
  get atWork(): boolean {
    return this.useFrom?.kind === "clip" && !!this.clips[this.useFrom.name]?.effort;
  }

  /** Whether the muscles in use are worked out from the pose or movement: without what that takes, or if so chosen, the
   * files give them. */
  get worksOut(): boolean {
    return !this.#choices.useGiven && !!this.#worker;
  }

  /** The muscles in use that others hide: those that `deepShown` bares; the hardest working first. */
  get beneath(): Structure[] {
    const worked = this.workedWhole;
    const hard = Object.entries(worked?.work ?? {}).filter(([, t]) => t >= CLEAR_WORK);
    const given = Object.values(this.use ?? {}).flatMap((by) => Object.entries(by));
    const works = new Map(worked ? hard.sort(([, a], [, b]) => b - a) : this.worksOut ? [] : given);
    const deep = new Set((this.meta.patches ?? []).flatMap((patch) => patch.deep));
    const hidden = new Map(this.meta.structures.filter((s) => deep.has(s.id) && !s.surface).map((s) => [s.id, s]));
    return [...works.keys()].flatMap((id) => hidden.get(id) ?? []);
  }

  // The muscles in use as they show, at the time of the clip or of its frame that was taken over.
  #useNow(): Use | null {
    const from = this.useFrom;
    const { use, effort, duration } = (from?.kind === "clip" && this.clips[from.name]) || {};
    return use && effort ? this.#onSide(useAt(use, effort, (from!.time ?? this.time) / duration!)) : this.use;
  }

  #onSide(use: Use): Use {
    return this.#choices.otherSide ? this.#mirror.use(use) : use;
  }

  /** Layers are the full model's; the lighter one is a single part. The comparison shows the full model whole. */
  applyLayers() {
    const layers = this.#choices.layers;
    const on = this.compare ? Object.fromEntries(Object.keys(layers).map((id) => [id, true])) : layers;
    const full = this.models.full!;
    model.leaveOut(full, this.meta, this.head, this.#hidden());
    const face = (this.meta.face?.layers ?? []).map((l) => [l.id, this.head === "face" && !!on[l.with!]]);
    model.setLayerVisibility(full, { ...on, ...Object.fromEntries(face) });
    model.setMode(full, this.#choices.mode, this.#choices.opacity, this.#seesThrough);
    this.#hooks.redraw();
  }

  get #seesThrough(): boolean {
    const { deepShown, mode } = this.#choices;
    return deepShown && mode === "normal" && this.variant === "full" && !this.compare;
  }

  // The cells drawn as glass: what covers the deep muscles in use or highlighted, or all of them where none is. What is
  // highlighted itself stays solid.
  #glass(roles: Roles): ReadonlySet<number> {
    const { highlight } = this.#choices;
    const sought = new Set(highlight);
    for (const [id, t] of Object.entries(this.workedWhole?.work ?? {}))
      if (t >= CLEAR_WORK) sought.add(this.cellOf.get(id)!);
    for (const role of ROLES) if (role !== "stretched") for (const c of intensities(roles[role]).keys()) sought.add(c);
    const patches = this.meta.patches ?? [];
    const over = patches.filter(({ deep }) => deep.some((id) => sought.has(this.cellOf.get(id) ?? -1)));
    const covers = (over.length ? over : patches).map(({ covering }) => this.cellOf.get(covering)!);
    return new Set(covers.filter((cell) => !highlight.has(cell)));
  }

  // The cells taken away, with those of the patches on them; none in the comparison, which shows the full model whole.
  #hidden(): ReadonlySet<number> {
    const { hidden } = this.#choices;
    if (this.compare || !hidden.size) return new Set();
    const on = (this.meta.patches ?? []).filter((p) => hidden.has(this.cellOf.get(p.covering) ?? -1));
    return new Set([...hidden, ...on.map((p) => p.cell)]);
  }

  // ---- where it is and how much room it takes (state/framing.ts)

  /** Where its joints are as it stands, or, `drawn`, on the way there. */
  world(drawn = false) {
    const { rotations, rootTranslation } = drawn ? model.currentPose(this.model) : this.currentPose();
    return this.rig.world(fromRotations(this.rig, rotations), rootTranslation);
  }

  /** The points of its skin that stick out farthest as it stands, or over the whole clip shown. */
  extent(): THREE.Vector3[] {
    if (!this.clip) return (this.#extent ??= new Extent().add(this.outline.points(this.world())).points);
    const key = `${this.clip} ${this.#choices.otherSide}`;
    const known = this.#extents.get(key);
    if (known) return known;
    const extent = new Extent();
    this.#look(this.clip, (at) => {
      for (let i = 0; i <= MOMENTS; i++) extent.add(this.outline.points(at((i / MOMENTS) * this.duration())));
    });
    this.#extents.set(key, extent.points);
    return extent.points;
  }

  /** The corners of the equipment it is on; none without. */
  equipment(): THREE.Vector3[] {
    const props = this.setup ? this.setups.get(this.setup) : null;
    return props ? cornersOf(new THREE.Box3().setFromObject(props)) : [];
  }

  /**
   * How much of the body the boxes it is on, a wall or a crate, hide from whoever looks from `out` (0 to 1): as it stands,
   * or as it is `drawn` on the way there.
   */
  hiddenFrom(out: THREE.Vector3, drawn = false): number {
    const across = this.#choices.otherSide ? -1 : 1;
    const boxes = this.motion
      .props(drawn ? this.#equipment : this.setup)
      .filter((p) => p.kind === "box")
      .map(({ at: [x, y, z], size }) =>
        new THREE.Box3().setFromCenterAndSize(new THREE.Vector3(across * x, y, z), new THREE.Vector3(...size!)),
      );
    if (!boxes.length) return 0;
    let [all, hidden] = [0, 0];
    const sight = new THREE.Ray(new THREE.Vector3(), out);
    for (const { from, to } of this.limbs(drawn)) {
      const long = from.distanceTo(to);
      sight.origin.lerpVectors(from, to, 0.5);
      all += long;
      if (boxes.some((box) => sight.intersectsBox(box))) hidden += long;
    }
    return hidden / all;
  }

  /** Drawn for whoever looks from `out`: what it is on is seen through where it hides the figure; null: it never is. */
  seenFrom(out: THREE.Vector3 | null) {
    const hidden = out ? this.hiddenFrom(out, true) : 0;
    this.#clear = 1 - (1 - THROUGH) * THREE.MathUtils.smoothstep(hidden, 0.1, 0.4);
    this.#fade();
  }

  // The equipment as much as is seen of it: it comes and goes on the way from one to another, and gives way to the figure.
  #fade() {
    const changes = this.#passage && this.#passage.leaves !== this.setup;
    this.materials.setOpacity(this.#clear * (changes ? equipped(this.arrived) : 1));
  }

  /** Its bones as it stands, or as it is `drawn` on the way there, each with the flesh round it. */
  limbs(drawn = false): Limb[] {
    const { rotation, position } = this.world(drawn);
    this.#bones ??= this.rig.joints
      .filter((j) => j.index > 0 && !j.ease && j.keeps === undefined && !j.driven)
      .map(({ index }) => {
        const next = this.rig.joints[this.rig.child(index)];
        const along = next ? next.offset : (this.outline.middle(index) ?? new THREE.Vector3()).multiplyScalar(2);
        return { joint: index, along, thick: this.outline.thickness(index, along) || BARE_LIMB };
      });
    return this.#bones.map(({ joint, along, thick }) => {
      const from = position[joint];
      return { joint, from, to: along.clone().applyQuaternion(rotation[joint]).add(from), thick };
    });
  }

  /** The middle of it as it is drawn. */
  middle(): THREE.Vector3 {
    return new THREE.Box3().setFromPoints(this.skinDrawn()).getCenter(new THREE.Vector3());
  }

  /** Points all over its skin as it is drawn. */
  skinDrawn(): THREE.Vector3[] {
    return this.outline.points(this.world(true));
  }

  /** The corners of the box round what is drawn of some cells, as the figure stands; none where none of them is drawn. */
  cornersOf(cells: ReadonlySet<number>): THREE.Vector3[] {
    if (!cells.size) return [];
    return cornersOf(this.#standing(() => cellsBox(this.model, cells, this.meta.palette.cells)));
  }

  /** How much is seen of some structures, by cell, through each of some cameras, as the figure stands. */
  seenBy(cameras: THREE.Camera[], cells: number[]): number[] {
    const { mode } = this.#choices;
    const lit = paintedCells(new Set(cells), mode, this.surfaceOf);
    const patches = (this.meta.patches ?? []).filter((p) =>
      [p.covering, ...(mode === "normal" ? p.deep : [])].some((id) => lit.has(this.cellOf.get(id)!)),
    );
    const all = new Set([...lit, ...patches.map((p) => p.cell)]);
    return this.#standing(() => this.pickers[this.variant]!.count(all, cameras));
  }

  // What `read` finds on the bones as the figure stands, also while they are drawn on the way there.
  #standing<T>(read: () => T): T {
    const drawn = this.#passage && model.currentPose(this.model);
    if (drawn) model.setPose(this.model, null, 0, this.currentPose());
    const found = read();
    if (drawn) model.setPose(this.model, null, 0, drawn);
    return found;
  }

  /** A place in the world as the nearest bone carries it, of the figure as it is `drawn` or as it stands. */
  spotAt(place: THREE.Vector3, drawn = true): Spot {
    const [line, near] = [new THREE.Line3(), new THREE.Vector3()];
    const far = ({ from, to, thick }: Limb) =>
      line.set(from, to).closestPointToPoint(place, true, near).distanceTo(place) - thick;
    const { joint } = this.limbs(drawn).reduce((a, b) => (far(b) < far(a) ? b : a));
    const { rotation, position } = this.world(drawn);
    return { joint, offset: place.clone().sub(position[joint]).applyQuaternion(rotation[joint].invert()) };
  }

  /** Where a spot is as the figure stands, or as it is `drawn` on the way there. */
  whereIs({ joint, offset }: Spot, drawn = false): THREE.Vector3 {
    const { rotation, position } = this.world(drawn);
    return offset.clone().applyQuaternion(rotation[joint]).add(position[joint]);
  }

  // The figure at times of a clip, as `look` asks for them; what is shown stays.
  #look(clip: string, look: (at: (time: number) => ReturnType<Rig["world"]>) => void) {
    const stood = this.#stands;
    const shown = model.currentPose(this.model);
    look((time) => {
      this.#pose(this.model, clip, time, null);
      const { turns, root } = this.#asPosed(model.currentPose(this.model));
      return this.rig.world(turns, root);
    });
    model.setPose(this.model, null, 0, shown);
    this.#stands = stood;
  }

  // ---- on its way to another pose (engine/passage.ts)

  /**
   * `change` what is shown, and draw the figure going there from where it is drawn now. All that reads its pose has the
   * new one at once. `pace`: how fast a clip shown is playing, so that it goes on from its movement. `seconds`: how
   * long it takes, 0 for not at all; without, as long as the way asks for. How long that is comes back.
   */
  pass(change: () => void, { pace = 0, seconds }: { pace?: number; seconds?: number } = {}): number {
    if (seconds === 0) {
      change();
      return 0;
    }
    const from = this.#drawn();
    const leaves = this.#equipment;
    const before = this.#passage ? this.#drawn(-MOMENT) : pace ? this.#drawn(-MOMENT * pace) : null;
    const { worked } = this;
    change();
    const way = new Passage(
      { rig: this.rig, lowest: (world) => this.outline.lowest(world) },
      from,
      this.#asPosed(this.currentPose()),
      { before: before && { posed: before, step: MOMENT }, seconds },
    );
    // a figure that is there already has no way to go; the view may have one, and takes as long as for the smallest
    if (way.still && !this.#passage && leaves === this.setup) return way.seconds;
    this.#passage = { way, begun: null, at: 0, leaves };
    this.#turning = worked && this.worked ? worked : null;
    this.#show();
    return way.seconds;
  }

  /** One frame on along the way to its pose, if it is on one, at `now` in seconds. */
  tick(now: number) {
    const passage = this.#passage;
    if (!passage) return;
    passage.begun ??= now - 1 / 60; // the first frame is under way already
    passage.at = now - passage.begun;
    if (passage.at >= passage.way.seconds) this.arrive();
    else this.#show();
  }

  /** On its way no more: drawn as it stands. */
  arrive() {
    if (!this.#passage) return;
    const pose = this.currentPose();
    [this.#passage, this.#stands] = [null, null];
    if (this.#turning) {
      this.#turning = null;
      this.repaint();
    }
    for (const v of this.shown) model.setPose(this.models[v]!, null, 0, pose);
    this.#fade();
    this.only(null);
    this.restretch();
    this.#hooks.redraw();
  }

  /** Seconds left of its way to its pose; 0 while it stands. */
  get passing(): number {
    return this.#passage ? Math.max(this.#passage.way.seconds - this.#passage.at, 0) : 0;
  }

  /** The share of its way that is behind it; 1 while it stands. */
  get arrived(): number {
    return this.#passage ? Math.min(this.#passage.at / this.#passage.way.seconds, 1) : 1;
  }

  // The figure as its way has it now, on its bones; its equipment comes once the one before has gone.
  #show() {
    const { way, at } = this.#passage!;
    this.#stands ??= model.currentPose(this.model);
    const { turns, root } = way.at(at, this.#asPosed(this.#stands));
    const pose = { rotations: toRotations(this.rig, turns), rootTranslation: root };
    for (const v of this.shown) model.setPose(this.models[v]!, null, 0, pose);
    this.#fade();
    this.only(null);
    if (this.#choices.stretchShown) this.restretch(pose);
    if (this.#turning) this.repaint();
    this.#hooks.redraw();
  }

  // The equipment drawn: on the way to another one that of the start for its first part.
  get #equipment(): string | null {
    const passage = this.#passage;
    return passage && this.arrived < CHANGE ? passage.leaves : this.setup;
  }

  // The pose drawn now, or some seconds of the way or the clip before.
  #drawn(seconds = 0): Posed {
    if (this.#passage) {
      const { way, at } = this.#passage;
      return way.at(Math.max(at + seconds, 0), this.#asPosed(this.currentPose()));
    }
    if (seconds && this.clip) {
      let posed: Posed | null = null;
      this.#look(this.clip, (at) => {
        at(Math.max(this.time + seconds, 0));
        posed = this.#asPosed(model.currentPose(this.model));
      });
      return posed!;
    }
    return this.#asPosed(this.currentPose());
  }

  #asPosed({ rotations, rootTranslation }: Pose): Posed {
    return { turns: fromRotations(this.rig, rotations), root: rootTranslation };
  }

  /** Whether a clip ends where it begins, so that it can run round without a jump. */
  closes(clip: string): boolean {
    let far = 0;
    this.#look(clip, (at) => {
      const [first, last] = [at(0).position, at(this.model.clips.get(clip)!.duration).position];
      far = Math.max(...first.map((p, j) => p.distanceTo(last[j])));
    });
    return far < SEAM;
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

  /** The positions of a layer of the model drawn as it is posed, for the checks in tools/ (api.ts). */
  skinnedPositions(layer: string, indices?: number[] | null) {
    return model.skinnedPositions(this.model, layer, indices);
  }

  // The models' clips by key are its GLB's and, put there with their frames, the library's and the open file's placed so
  // far and the clip being made.
  #put(key: string, frames: Played) {
    this.#extents.clear();
    const joints = this.rig.joints.map((j) => j.name);
    for (const figure of Object.values(this.models))
      figure!.clips.set(key, model.framesClip(figure!, key, joints, frames));
  }

  /** The clip being made played on the models, in the place of the one made before. */
  setMade() {
    for (const figure of Object.values(this.models)) {
      for (const [key, clip] of figure!.clips) {
        if (!key.startsWith(MAKING)) continue;
        figure!.mixer.uncacheClip(clip);
        figure!.clips.delete(key);
      }
    }
    const { made, madeKey } = this.#making();
    if (made) this.#put(madeKey!, made.frames);
  }

  // The pose goes to every figure drawn: in the comparison both.
  setPose(clip: string | null, time: number, pose: Pose | null) {
    [this.#stands, this.#extent] = [null, null];
    for (const v of this.shown) this.#pose(this.models[v]!, clip, time, pose);
  }

  // A pose or a clip's frame comes onto a model here only, as its mirror image where the other side is chosen, so that
  // whatever reads what is shown off the model reads the side shown.
  #pose(figure: model.Model, clip: string | null, time: number, pose: Pose | null) {
    model.setPose(figure, clip, time, pose);
    if (this.#choices.otherSide) model.setPose(figure, null, 0, this.#mirror.pose(model.currentPose(figure)));
  }

  /**
   * Draw one model only, none and no equipment (`"none"`: another figure's pane), or (null) those that are on. `pick`: to
   * find what is under the pointer, where the equipment the figure is seen through is not in the way.
   */
  only(variant: Variant | "none" | null, pick = false) {
    for (const [v, f] of Object.entries(this.models)) {
      f.scene.visible = variant === null ? this.compare || v === this.variant : v === variant;
    }
    const equipment = pick && this.#clear < 1 ? null : this.#equipment;
    for (const [id, group] of this.setups) group.visible = variant !== "none" && id === equipment;
  }

  /**
   * Show what a view names: its clip at its time, else its pose, else its own pose with its holds, on its equipment.
   * `clip` is the clip's key.
   */
  showNamed(view: Partial<DebugState>, clip: string | null) {
    if (view.clip) this.applyPose(clip, view.clip.time);
    else if (view.pose) this.applyPose(null, 0, this.motion.keyOf("pose", view.pose));
    else if (view.angles) {
      // the pose or clip the own pose was taken over from
      this.useFrom = view.useFrom
        ? { ...view.useFrom, name: this.motion.keyOf(view.useFrom.kind, view.useFrom.name) }
        : null;
      const targets = view.hold ? this.placer.targets(view.hold, this.motion.props(view.setup)) : [];
      const held = targets.filter((h) => h.target !== "pin") as Held[];
      this.own.start(view.angles, view.rootTranslation ?? [0, 0, 0], { holds: held, reach: view.reach });
      if (view.setup !== undefined) this.showSetup(view.setup); // an own pose keeps the equipment it was made on
    }
  }

  /**
   * The pose a view names, as the other body in the comparison of the sexes takes it (state/other.svelte.ts), going
   * there over `seconds`: a clip of the library has its frames placed first, an own pose is placed anew. Resolves
   * whether it could.
   */
  async take(view: Partial<DebugState>, seconds = 0): Promise<boolean> {
    try {
      const clip = view.clip ? this.motion.keyOf("clip", view.clip.name) : null;
      await this.whenPlaced(clip, () => void this.pass(() => this.showNamed(view, clip), { seconds }));
      if (clip && this.clip !== clip) return false; // its frames cannot be placed on this body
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

  /** On a stage, its models with all its equipment, or off it (null): kept as it is, and not drawn whatever it is told. */
  standOn(stage: THREE.Object3D | null) {
    this.arrive();
    const models = Object.values(this.models).map((m) => m!.scene);
    for (const group of [...models, ...this.loadedSetups.values(), ...this.setups.values()]) {
      if (stage) stage.add(group);
      else group.removeFromParent();
    }
  }

  duration() {
    return this.model.clips.get(this.clip!)!.duration;
  }

  // `then` once the clip of `key` can play: at once, else when its frames are placed, `loading` showing how far.
  // A pick meanwhile drops the placing; a clip whose frames cannot be placed is named in `failed`.
  whenPlaced(key: string | null, then: () => void): Promise<void> {
    this.#unstep();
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
        this.#put(key!, clip.frames);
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

  /** The placing of a clip's frames under way stopped, and a pose stepped to that waits dropped. */
  drop() {
    this.#unstep();
    this.#loader?.abort();
    [this.#loader, this.loading, this.#pending] = [null, null, null];
  }

  /** `then` once the stepping pauses, which shows `pose`; `placing` names it meanwhile. */
  later(pose: string, then: () => void) {
    this.drop();
    this.placing = pose;
    this.#pick = setTimeout(then, STEP_PAUSE);
  }

  #unstep() {
    clearTimeout(this.#pick);
    this.placing = null;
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
    if (this.#hooks.editing?.()) this.takeOver();
  }

  showSetup(name: string | null) {
    if (name && !this.setups.has(name)) throw new Error(`unknown setup ${name}`);
    if (name) {
      this.materials.show();
      this.setups.get(name)!.scale.x = this.#choices.otherSide ? -1 : 1; // turned over with what is in it
    }
    this.setup = name;
    showSetup(this.setups, this.#equipment);
    this.#hooks.redraw();
  }

  // The rings of the setup on stage where the hands that hold them put them, else hanging (engine/rings.ts): the hold
  // of the clip at its time, of the pose, or of the own pose.
  placeEquipment() {
    if (this.#passage && !this.#stands) this.#show(); // a clip's next frame, on the way to it
    const group = this.setup ? this.setups.get(this.setup) : null;
    const props = group ? this.props() : [];
    if (!group || !props.some((p) => p.kind === "ring" || p.kind === "band")) return;
    const bones = this.model.boneByName;
    const goal = this.#passage && this.world();
    const shown = (joint: string) => {
      const j = this.rig.index.get(joint)!;
      if (!goal) return bones.get(joint)!.matrixWorld;
      return new THREE.Matrix4().compose(goal.position[j], goal.rotation[j], new THREE.Vector3(1, 1, 1));
    };
    const world = this.#choices.otherSide ? this.#mirror.world(shown) : shown; // the group turns them over (showSetup)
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

  /**
   * What an anchor of the own pose is held on: `floor`, `pin` (where it is now), a prop of the setup on stage by its
   * id (along a cylinder, or on the face of a box nearest the anchor), or nothing. The figure is placed anew by its
   * holds at once; letting the last one go sets it down on the floor.
   */
  setHold(name: string, on: string | null) {
    if (!this.own.angles) return;
    const anchor = this.placer.anchors.get(name);
    if (!anchor) throw new Error(`no anchor ${name}`);
    if (on !== null && !this.holdChoices(name).includes(on)) throw new Error(`${name} cannot be held on ${on}`);
    this.own.holdOn(anchor, on === null ? null : this.target(anchor, on));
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
    if (prop.kind === "band") throw new Error(`${prop.id} is a band: it holds nothing`);
    if (prop.kind === "cylinder") {
      const axis = new THREE.Vector3().setComponent("xyz".indexOf(prop.axis), 1);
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
      .map((d, i) => d / prop.size[i]);
    const i = away.map(Math.abs).indexOf(Math.max(...away.map(Math.abs)));
    const normal = new THREE.Vector3().setComponent(i, Math.sign(away[i]) || 1);
    return {
      ...toTarget("plane", at.addScaledVector(normal, prop.size[i] / 2), normal, prop.id),
      half: halfOf(prop.size),
    };
  }

  // The props of the setup on stage (state/files.ts).
  props(): PropSpec[] {
    return this.motion.props();
  }

  /** What an anchor can be held on: the floor, a pin where it has a point, and the props of the setup on stage. */
  holdChoices(name: string): string[] {
    const point = this.placer.anchors.get(name)?.joint !== null;
    const hand = !!this.meta.anchors[name]?.along; // a ring holds a hand's place on a bar (engine/rings.ts)
    // a band holds nothing (engine/bands.ts)
    const props = this.props().filter((p) =>
      p.kind === "ring" ? hand : p.kind !== "band" && (point || p.kind === "box"),
    );
    return ["floor", ...(point ? ["pin"] : []), ...props.map((p) => p.id)];
  }

  /** The own pose, else what is shown, as an entry for rig/motion.yaml. */
  poseText(): string {
    const { own } = this;
    const kept = own.angles &&
      own.holds?.length && {
        setup: this.setup,
        hold: this.placer.describe(own.holds),
        props: this.props(),
        reach: own.reach,
      };
    return poseSpec("my_pose", own.angles ?? this.currentAngles(), kept || undefined);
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
    const shown = this.currentPose();
    model.setPose(this.model, null, 0, null);
    for (const [id, { mesh, beside }] of Object.entries(this.model.layers)) {
      if (beside) continue; // the same contact surfaces as the pipeline, even when the face is visible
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

  // The pose shown, on the model drawn; while the figure is drawn on its way there, where it goes.
  currentPose(): Pose {
    return this.#stands ?? model.currentPose(this.model);
  }

  // Named angles of whatever is shown; the figure does not move.
  currentAngles(): Angles {
    return this.rig.anglesOf(fromRotations(this.rig, this.currentPose().rotations));
  }

  // Continue from what is shown as an own pose, with its holds and the legs that reach.
  takeOver() {
    this.#hooks.onTake?.();
    if (this.clip && this.useFrom) this.useFrom = { ...this.useFrom, time: this.time };
    const shown = this.currentPose();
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
    const group = propsOf(name, props, this.materials);
    this.model.scene.parent?.add(group);
    this.loadedSetups.set(name, group);
    if (!this.opened?.setups[name]) this.setups.set(name, group);
    return true;
  }

  // A file opened, or none: its clips go on the figures, its setups on stage, the clip being made is played on top
  // of it, and what is shown is shown anew.
  open(opened: Opened | null) {
    this.drop();
    this.failed = { poses: {}, clips: {} }; // a file opened anew is tried anew
    for (const pose of this.seen) if (pose.startsWith(FILE)) this.seen.delete(pose); // placed anew when shown
    for (const figure of Object.values(this.models)) {
      for (const key of figure!.clips.keys()) if (key.startsWith(FILE)) figure!.clips.delete(key);
    }
    for (const clip of opened?.clips ?? []) {
      if (opened!.loaded(clip.name)) this.#put(FILE + clip.name, clip.frames); // the others once placed (whenPlaced)
    }
    const stage = this.model.scene.parent;
    for (const name of Object.keys(this.opened?.setups ?? {})) {
      const group = this.setups.get(name);
      group?.removeFromParent();
      this.setups.delete(name);
    }
    showSetup(this.loadedSetups, null); // one the file replaces stays hidden
    for (const [name, group] of this.loadedSetups) this.setups.set(name, group); // the examples' back
    for (const [name, props] of Object.entries(opened?.setups ?? {})) {
      const group = propsOf(name, props, this.materials);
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

  /** The structure a cell stands for, a patch's for the one it lies on; null for a cell without one. */
  named(cell: number): Structure | null {
    const id = this.patchOf.get(cell)?.covering ?? this.structureOf.get(cell);
    return this.meta.structures.find((s) => s.id === id) ?? null;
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
    const world = this.world(true);
    const centre = centreOfMass(this.#segments, world);
    const top = guideTop(world);
    for (const guide of this.#guides.values()) guide.place(centre, top);
  }

  // The stretched structures of what is shown, or of the `pose` drawn on the way there; repaints only when they change by
  // more than a colour step.
  restretch(pose?: Pose) {
    if (!pose) this.#rework();
    const cells = this.#choices.stretchShown
      ? this.stretch.stretchedCells(fromRotations(this.rig, (pose ?? this.currentPose()).rotations))
      : new Map<number, number>();
    const same = (c: number, t: number) => Math.abs((this.stretched.get(c) ?? -1) - t) < 0.004;
    if (cells.size === this.stretched.size && [...cells].every(([c, t]) => same(c, t))) return;
    this.stretched = cells;
    this.repaint();
  }

  get #worker(): Work | null {
    const { meta, rig } = this;
    if (this.#work === undefined)
      this.#work = meta.work && meta.muscles && meta.masses ? new Work(meta, rig, new Pulls(meta, rig)) : null;
    return this.#work;
  }

  // How hard the muscles work in what is shown; repaints only where it shows.
  #rework() {
    clearTimeout(this.#again);
    const shown = this.#choices.useShown && this.worksOut;
    const began = performance.now();
    if (shown && this.own.angles && began < this.#rested) {
      this.#again = setTimeout(() => this.#rework(), this.#rested - began);
      return;
    }
    const before = this.worked;
    const [worked, whole] = shown ? this.#workNow() : [null, null];
    const took = performance.now() - began;
    this.#rested = took > SLOW ? began + (1 + REST) * took : 0;
    if (worked === before) return;
    [this.worked, this.workedWhole] = [worked, whole];
    const alike = (id: string, t: number) => Math.abs((before!.work[id] ?? 0) - t) < 0.004;
    if (!worked || !before || !Object.entries(worked.work).every(([id, t]) => alike(id, t))) this.repaint();
  }

  // What works now, and over the whole of a clip.
  #workNow(): [Worked, Worked] {
    const { otherSide } = this.#choices;
    const seen = (worked: Worked) =>
      otherSide ? { ...worked, work: this.#mirror.use({ drives: worked.work }).drives! } : worked;
    if (this.clip) {
      const course = this.#course(this.clip);
      return [seen(course.at(this.time)), seen(course.whole)];
    }
    const shown = this.currentPose();
    const pose = otherSide ? this.#mirror.pose(shown) : shown; // as it is written
    const q = fromRotations(this.rig, pose.rotations);
    const held = this.own.angles ? (this.own.holds ?? []) : (this.#heldNow(pose) ?? []);
    const world = this.rig.world(q, pose.rootTranslation);
    const found = seen(this.#worker!.of(q, world, { held, props: this.props(), stands: !held.length }));
    return [found, found];
  }

  // The work over a clip, on the side it is written.
  #course(key: string): Course {
    const played = this.model.clips.get(key)!;
    const known = this.#courses.get(played);
    if (known) return known;
    const { loop = false, holds, setup }: Partial<Clip> = this.clips[key] ?? {};
    const read = model.clipReader(this.model, key);
    const props = this.motion.props(setup);
    const course = new Course(this.#worker!, {
      last: Math.round(played.duration * 30),
      loop,
      posed: (frame) => {
        const { rotations, rootTranslation } = read(frame / 30);
        const q = fromRotations(this.rig, rotations);
        return { q, world: this.rig.world(q, rootTranslation) };
      },
      support: (frame, world) => {
        const hold = holds?.filter((h) => h.time <= frame / 30 + 1e-6).at(-1)?.hold;
        if (hold && !Object.keys(hold).length) return null;
        return { held: hold ? this.own.heldIn(hold, world) : [], props };
      },
    });
    this.#courses.set(played, course);
    return course;
  }

  // The muscles in use of a pose or clip, at the time shown; repaints only where they are shown and it shows.
  showUse(from: UseSource | null) {
    const { useFrom } = this;
    if (from?.kind !== useFrom?.kind || from?.name !== useFrom?.name || from?.time !== useFrom?.time)
      this.useFrom = from;
    if (!this.#choices.useShown || this.worksOut) return;
    const { use, atWork } = this.#painted;
    if (atWork !== this.atWork || differ(use, this.#useNow())) this.repaint();
  }

  repaint() {
    const highlight = paintedCells(this.#choices.highlight, this.#choices.mode, this.surfaceOf);
    const cellOf = this.cellOf;
    const { use, atWork } = (this.#painted =
      this.#choices.useShown && !this.worksOut
        ? { use: this.#useNow(), atWork: this.atWork }
        : { use: null, atWork: false });
    // a covered muscle lights its cover too, at the highest intensity among those beneath it
    const add = (cells: Map<number, number>, cell: number | undefined, t: number) => {
      if (cell === undefined) return;
      for (const c of paintedCells(new Set([cell]), this.#choices.mode, this.surfaceOf)) {
        cells.set(c, Math.max(t, cells.get(c) ?? 0));
      }
    };
    const roles: Roles = Object.fromEntries(
      ROLES.map((role) => {
        const cells = new Map<number, number>();
        for (const [id, t] of Object.entries(this.#choices.roles[role] ?? {})) add(cells, cellOf.get(id), t);
        if (role === "stretched") for (const [c, t] of this.stretched) add(cells, c, t);
        else for (const [id, t] of Object.entries(use?.[role] ?? {})) add(cells, cellOf.get(id), t);
        return [role, cells];
      }),
    );
    const colored = roleColors(roles, atWork);
    const working = new Map<number, number>();
    const { worked } = this;
    const drawn = worked && this.#turning ? between(this.#turning, worked, this.arrived) : worked;
    for (const [id, t] of Object.entries(drawn?.work ?? {})) if (t > LEAST_WORK) add(working, cellOf.get(id), t);
    // a muscle whose role is given keeps it, and one that is stretched further than it works stays blue
    const { stretched, ...given } = roles;
    const [blue, taken] = [intensities(stretched), Object.values(given).map(intensities)];
    for (const [cell, t] of working)
      if (t >= (blue.get(cell) ?? 0) && !taken.some((cells) => cells.has(cell))) colored.set(cell, workColor(t));
    const solidOnly = this.#choices.mode !== "normal";
    const glass = this.#seesThrough ? this.#glass(roles) : undefined;
    const bared =
      glass || (this.variant === "full" && this.#hidden().size)
        ? (this.#deep ??= model.deepCells(this.models.full!, this.meta))
        : undefined;
    paintPalette(this.palette, this.meta, { highlight, colored, solidOnly, bared, glass });
    paintPalette(this.veilPalette, this.meta, { highlight, colored, copyPatches: solidOnly, glass, veil: true });
    for (const v of this.shown) this.pickers[v]!.sync(this.palette); // the hidden model has no pick
    this.#hooks.redraw();
  }
}

// The metadata with how hard the muscles of its clips work, which the examples' motion file says.
function withEfforts(meta: Meta, motion?: MotionFile): Meta {
  if (!meta.clips.some((clip) => motion?.clips?.[clip.name]?.effort)) return meta;
  const ids = new Set(meta.structures.map((s) => s.id));
  const clips = meta.clips.map((clip) => {
    const effort = motion!.clips![clip.name]?.effort;
    return effort ? { ...clip, effort: sided(effort, ids) } : clip;
  });
  return { ...meta, clips };
}

// The corners of a box; none of an empty one.
function cornersOf(box: THREE.Box3): THREE.Vector3[] {
  if (box.isEmpty()) return [];
  const { min, max } = box;
  return [0, 1, 2, 3, 4, 5, 6, 7].map(
    (i) => new THREE.Vector3(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z),
  );
}

// How much is seen of the equipment at a share of the way: that of the start goes, then that of the goal comes.
function equipped(share: number): number {
  const s = share < CHANGE ? 1 - share / (0.7 * CHANGE) : (share - CHANGE) / (1 - CHANGE);
  return THREE.MathUtils.smoothstep(s, 0, 1);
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
 * A body's figure as the folder of the models has it, but its pickers, which need the stage: metadata, full model,
 * equipment and examples; the rest joins it later (`FigureParts.later`). `glb`: another GLB of its, for the model it
 * belongs to, which it starts on. `progress` hears the share of the full model that is there, most of what is loaded (0
 * to 1).
 */
export async function loadFigure(
  base: string,
  shelf: string,
  body: Body,
  glb: string | null = null,
  progress?: (share: number) => void,
): Promise<Omit<FigureParts, "pickers">> {
  const res = await fetchFile(base + body.metadata);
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
  const examples = async (): Promise<MotionFile> => {
    if (!meta.files.motion) return {};
    const found = await fetch(base + meta.files.motion);
    if (!found.ok) throw new Error(`motion file not found (${found.status})`);
    return found.json();
  };
  const materials = new Materials(meta.finishes);
  const load = (v: Variant, hears?: (share: number) => void) =>
    model.loadModel(base + files[v], meta, palette, veilPalette, v, hears, fetchFile(base + files[v]));
  const [full, lighter, setups, motion] = await Promise.all([
    load("full", progress),
    start === "lite" ? load("lite") : undefined,
    loadSetups(base, meta, materials),
    examples(),
  ]);

  const own = body.id === "male" ? shelf : `${shelf}${body.id}/`; // the library of each body in a folder of its own
  const later: FigureParts["later"] = {
    async library(figure, hears) {
      const pause = () => new Promise((done) => setTimeout(done)); // in which the page goes on
      for (const file of await readLibrary(own, hears)) {
        const read = figure.motion.read(file);
        await pause();
        figure.motion.shelve(read);
        await pause();
      }
    },
  };
  if (files.lite && !lighter) later.lite = async (figure, hears) => figure.addLite(await load("lite", hears));
  if (meta.face) {
    const face = { file: meta.face.files.glbMeshopt, layers: meta.face.layers };
    later.face = async (figure, hears) =>
      figure.addBeside(face, await model.loadBeside(base, face, hears, fetchFile(base + face.file)));
  }
  const figures = { full, ...(lighter && { lite: lighter }) };
  const drawn = { figures, setups, materials, palette, veilPalette, outline: Outline.of(full, meta) };
  return { meta, body, files, start, motion, later, ...drawn };
}

/** A picker for each model of a figure, drawing the stage with the renderer. */
export function pickersOf(
  renderer: THREE.WebGLRenderer,
  stage: THREE.Scene,
  { meta, figures }: Pick<FigureParts, "meta" | "figures">,
): Partial<Record<Variant, Picker>> {
  return Object.fromEntries(Object.entries(figures).map(([v, m]) => [v, createPicker(renderer, stage, m!, meta)]));
}
