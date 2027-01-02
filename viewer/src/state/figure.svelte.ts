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
import { Materials, dropProps, loadSetups, propsOf, showSetup } from "../engine/props";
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
import { OwnPose, type OwnSnapshot } from "./own.svelte";

export interface Choices {
  readonly mode: Mode;
  readonly opacity: number;
  readonly highlight: ReadonlySet<number>;
  readonly hidden: ReadonlySet<number>;
  readonly roles: Partial<Record<Role, Record<string, number>>>;
  readonly useShown: boolean;
  readonly useGiven: boolean;
  readonly stretchShown: boolean;
  readonly deepShown: boolean;
  readonly otherSide: boolean;
  readonly layers: Record<string, boolean>;
  readonly head: Head;
}

export interface FigureHooks {
  choices: Choices;
  redraw(): void;
  making?(): { made: (Clip & { frames: Played }) | null; madeKey: string | null; making: Making | null } | undefined;
  onOwn?(): void;
  onTake?(): void;
  open?(opened: Opened | null): void;
  record?(kind?: string): void;
  editing?(): boolean;
  picker?(model: model.Model): Picker;
  joined?(): void;
}

export type Later = "face" | "lite" | "library";

export interface FigureParts {
  meta: Meta;
  body?: Body;
  files: Partial<Record<Variant, string>>;
  figures: Partial<Record<Variant, model.Model>>;
  setups: Map<string, THREE.Group>;
  materials?: Materials;
  palette: THREE.DataTexture;
  veilPalette: THREE.DataTexture;
  pickers: Partial<Record<Variant, Picker>>;
  start: Variant;
  motion?: MotionFile;
  surface?: Surface;
  outline?: Outline;
  library?: Shelved[];
  later?: Partial<Record<Later, (figure: Figure, progress: (share: number) => void) => Promise<void>>>;
}

export const PANES: Variant[] = ["full", "lite"];

const NONE = { made: null, madeKey: null, making: null };
const CLIP_EXTENT_SAMPLES = 12;
const VELOCITY_STEP_SECONDS = 1 / 240;
const SEAM = 0.02;
const BARE_LIMB = 0.08;
const CHANGE = 0.5;
const THROUGH = 0.12;
const SLOW_WORK_MS = 8;
const PAUSE_PER_WORK_TIME = 3;
const STEP_PAUSE = 150;

export class Figure {
  variant = $state<Variant>("full");
  compare = $state(false);
  stretched = $state.raw<ReadonlyMap<number, number>>(new Map());
  worked = $state.raw<Worked | null>(null);
  workedWhole = $state.raw<Worked | null>(null);
  useFrom = $state.raw<UseSource | null>(null);

  clip = $state<string | null>(null);
  time = $state(0);
  pose = $state<string | null>(null);
  setup = $state<string | null>(null);

  missing = $state.raw<Partial<Record<Later, { share: number; problem: string }>>>({});
  shelves = $state.raw<Shelf[]>([]);
  opened = $state.raw<Opened | null>(null);
  loading = $state.raw<{ clip: string; done: number } | null>(null);
  placing = $state<string | null>(null);
  failed = $state.raw<{ poses: Record<string, string>; clips: Record<string, string> }>({ poses: {}, clips: {} });

  readonly meta: Meta;
  readonly body: BodyId;
  readonly rig: Rig;
  readonly stretch: Stretch;
  readonly #mirror: Mirror;
  #painted: { use: Use | null; atWork: boolean } = { use: null, atWork: false };
  #work: Work | null | undefined;
  #courses = new WeakMap<THREE.AnimationClip, Course>();
  #rested = 0;
  #again: ReturnType<typeof setTimeout> | undefined;
  #turning: Worked | null = null;
  readonly placer: Holds;
  readonly own: OwnPose;
  files: Partial<Record<Variant, string>>;
  models: Partial<Record<Variant, model.Model>>;
  model: model.Model;
  readonly outline: Outline;
  #bones: { joint: number; along: THREE.Vector3; thick: number }[] | undefined;
  #passage: { way: Passage; begun: number | null; at: number; leaves: string | null } | null = null;
  #stands: Pose | null = null;
  #extents = new Map<string, THREE.Vector3[]>();
  #extent: THREE.Vector3[] | null = null;
  #clear = 1;
  #deep: ReadonlySet<number> | undefined;
  #segments: Segment[];
  #guides = new Map<Variant, Guide>();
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
  #loader: AbortController | null = null;
  #pending: { clip: string; then: () => void; done: Promise<void> } | null = null;
  #pick: ReturnType<typeof setTimeout> | undefined;
  seen = new Set<string>();
  loadedSetups: Map<string, THREE.Group>;
  readonly materials: Materials;
  motion: MotionFiles;
  readonly examples: MotionFile;
  #later: NonNullable<FigureParts["later"]>;
  #coming = new Map<Later, Promise<void>>();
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

  bring(part: Later): Promise<void> {
    const known = this.#coming.get(part);
    if (known || !this.missing[part]) return known ?? Promise.resolve();
    const stands = (share: number, problem = "") => (this.missing = { ...this.missing, [part]: { share, problem } });
    stands(0);
    let ended = false;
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

  async complete() {
    await Promise.allSettled((Object.keys(this.missing) as Later[]).map((part) => this.bring(part)));
  }

  addBeside(beside: model.Beside, parts: THREE.SkinnedMesh[]) {
    model.addBeside(this.models.full!, this.meta, beside, parts, this.palette, this.veilPalette);
    this.#deep = undefined;
  }

  addLite(lite: model.Model) {
    const { full } = this.models;
    for (const [key, clip] of full!.clips) if (!lite.clips.has(key)) lite.clips.set(key, clip);
    model.setMode(lite, "normal", this.#choices.opacity);
    this.models = { ...this.models, lite };
    this.pickers = { ...this.pickers, lite: this.#hooks.picker!(lite) };
    this.only(null);
    full!.scene.parent?.add(lite.scene);
  }

  get poses(): Record<string, Pose> {
    return this.motion.poses;
  }

  get clips(): Record<string, Clip> {
    return this.motion.clips;
  }

  #making() {
    return this.#hooks.making?.() ?? NONE;
  }

  get file(): string {
    return this.files[this.variant]!;
  }

  get hasLite(): boolean {
    return !!this.files.lite;
  }

  get head(): Head {
    return this.meta.face && !this.missing.face ? this.#choices.head : "plain";
  }

  get shown(): Variant[] {
    return this.compare ? PANES : [this.variant];
  }

  show(variant: Variant, compare: boolean) {
    this.variant = variant;
    this.compare = compare;
    this.model = this.models[variant]!;
    this.only(null);
    this.applyLayers();
    this.#reshow();
  }

  turnOver() {
    this.arrive();
    this.#reshow();
    this.showSetup(this.setup);
    this.restretch();
    this.repaint();
  }

  #reshow() {
    if (this.own.angles) this.own.reshow();
    else this.setPose(this.clip, this.time, this.pose ? this.poses[this.pose] : null);
  }

  get use(): Use | null {
    const from = this.useFrom;
    const { use } = (from?.kind === "clip" ? this.clips[from.name] : from && this.poses[from.name]) ?? {};
    return use ? this.#onSide(use) : null;
  }

  get atWork(): boolean {
    return this.useFrom?.kind === "clip" && !!this.clips[this.useFrom.name]?.effort;
  }

  get worksOut(): boolean {
    return !this.#choices.useGiven && !!this.#worker;
  }

  get beneath(): Structure[] {
    const worked = this.workedWhole;
    const hard = Object.entries(worked?.work ?? {}).filter(([, t]) => t >= CLEAR_WORK);
    const given = Object.values(this.use ?? {}).flatMap((by) => Object.entries(by));
    const works = new Map(worked ? hard.sort(([, a], [, b]) => b - a) : this.worksOut ? [] : given);
    const deep = new Set((this.meta.patches ?? []).flatMap((patch) => patch.deep));
    const hidden = new Map(this.meta.structures.filter((s) => deep.has(s.id) && !s.surface).map((s) => [s.id, s]));
    return [...works.keys()].flatMap((id) => hidden.get(id) ?? []);
  }

  #useNow(): Use | null {
    const from = this.useFrom;
    const { use, effort, duration } = (from?.kind === "clip" && this.clips[from.name]) || {};
    return use && effort ? this.#onSide(useAt(use, effort, (from!.time ?? this.time) / duration!)) : this.use;
  }

  #onSide(use: Use): Use {
    return this.#choices.otherSide ? this.#mirror.use(use) : use;
  }

  applyLayers() {
    const layers = this.#choices.layers;
    const on = this.compare ? Object.fromEntries(Object.keys(layers).map((id) => [id, true])) : layers;
    const full = this.models.full!;
    model.leaveOut(full, this.meta, this.head, this.#hidden());
    const face = (this.meta.face?.layers ?? []).map((l) => [l.id, this.head === "face" && !!on[l.with!]]);
    const limbs = this.meta.layers.filter((l) => l.with).map((l) => [l.id, !!on[l.with!]]);
    model.setLayerVisibility(full, { ...on, ...Object.fromEntries([...limbs, ...face]) });
    model.setMode(full, this.#choices.mode, this.#choices.opacity, this.#seesThrough);
    this.#hooks.redraw();
  }

  get #seesThrough(): boolean {
    const { deepShown, mode } = this.#choices;
    return deepShown && mode === "normal" && this.variant === "full" && !this.compare;
  }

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

  #hidden(): ReadonlySet<number> {
    const { hidden } = this.#choices;
    if (this.compare || !hidden.size) return new Set();
    const on = (this.meta.patches ?? []).filter((p) => hidden.has(this.cellOf.get(p.covering) ?? -1));
    return new Set([...hidden, ...on.map((p) => p.cell)]);
  }

  world(drawn = false) {
    const { rotations, rootTranslation } = drawn ? model.currentPose(this.model) : this.currentPose();
    return this.rig.world(fromRotations(this.rig, rotations), rootTranslation);
  }

  extent(): THREE.Vector3[] {
    if (!this.clip) return (this.#extent ??= new Extent().add(this.outline.points(this.world())).points);
    const key = `${this.clip} ${this.#choices.otherSide}`;
    const known = this.#extents.get(key);
    if (known) return known;
    const extent = new Extent();
    this.#look(this.clip, (at) => {
      for (let i = 0; i <= CLIP_EXTENT_SAMPLES; i++)
        extent.add(this.outline.points(at((i / CLIP_EXTENT_SAMPLES) * this.duration())));
    });
    this.#extents.set(key, extent.points);
    return extent.points;
  }

  equipment(): THREE.Vector3[] {
    const props = this.setup ? this.setups.get(this.setup) : null;
    return props ? cornersOf(new THREE.Box3().setFromObject(props)) : [];
  }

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

  seenFrom(out: THREE.Vector3 | null) {
    const hidden = out ? this.hiddenFrom(out, true) : 0;
    this.#clear = 1 - (1 - THROUGH) * THREE.MathUtils.smoothstep(hidden, 0.1, 0.4);
    this.#fade();
  }

  #fade() {
    const changes = this.#passage && this.#passage.leaves !== this.setup;
    this.materials.setOpacity(this.#clear * (changes ? equipped(this.arrived) : 1));
  }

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

  middle(): THREE.Vector3 {
    return new THREE.Box3().setFromPoints(this.skinDrawn()).getCenter(new THREE.Vector3());
  }

  skinDrawn(): THREE.Vector3[] {
    return this.outline.points(this.world(true));
  }

  cornersOf(cells: ReadonlySet<number>): THREE.Vector3[] {
    if (!cells.size) return [];
    return cornersOf(this.#standing(() => cellsBox(this.model, cells, this.meta.palette.cells)));
  }

  seenBy(cameras: THREE.Camera[], cells: number[]): number[] {
    const { mode } = this.#choices;
    const lit = paintedCells(new Set(cells), mode, this.surfaceOf);
    const patches = (this.meta.patches ?? []).filter((p) =>
      [p.covering, ...(mode === "normal" ? p.deep : [])].some((id) => lit.has(this.cellOf.get(id)!)),
    );
    const all = new Set([...lit, ...patches.map((p) => p.cell)]);
    return this.#standing(() => this.pickers[this.variant]!.count(all, cameras));
  }

  #standing<T>(read: () => T): T {
    const drawn = this.#passage && model.currentPose(this.model);
    if (drawn) model.setPose(this.model, null, 0, this.currentPose());
    const found = read();
    if (drawn) model.setPose(this.model, null, 0, drawn);
    return found;
  }

  spotAt(place: THREE.Vector3, drawn = true): Spot {
    const [line, near] = [new THREE.Line3(), new THREE.Vector3()];
    const far = ({ from, to, thick }: Limb) =>
      line.set(from, to).closestPointToPoint(place, true, near).distanceTo(place) - thick;
    const { joint } = this.limbs(drawn).reduce((a, b) => (far(b) < far(a) ? b : a));
    const { rotation, position } = this.world(drawn);
    return { joint, offset: place.clone().sub(position[joint]).applyQuaternion(rotation[joint].invert()) };
  }

  whereIs({ joint, offset }: Spot, drawn = false): THREE.Vector3 {
    const { rotation, position } = this.world(drawn);
    return offset.clone().applyQuaternion(rotation[joint]).add(position[joint]);
  }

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

  pass(change: () => void, { pace = 0, seconds }: { pace?: number; seconds?: number } = {}): number {
    if (seconds === 0) {
      change();
      return 0;
    }
    const from = this.#drawn();
    const leaves = this.#equipment;
    const before = this.#passage
      ? this.#drawn(-VELOCITY_STEP_SECONDS)
      : pace
        ? this.#drawn(-VELOCITY_STEP_SECONDS * pace)
        : null;
    const { worked } = this;
    change();
    const way = new Passage(
      { rig: this.rig, lowest: (world) => this.outline.lowest(world) },
      from,
      this.#asPosed(this.currentPose()),
      { before: before && { posed: before, step: VELOCITY_STEP_SECONDS }, seconds },
    );
    if (way.still && !this.#passage && leaves === this.setup) return way.seconds;
    this.#passage = { way, begun: null, at: 0, leaves };
    this.#turning = worked && this.worked ? worked : null;
    this.#show();
    return way.seconds;
  }

  tick(now: number) {
    const passage = this.#passage;
    if (!passage) return;
    passage.begun ??= now - 1 / 60;
    passage.at = now - passage.begun;
    if (passage.at >= passage.way.seconds) this.arrive();
    else this.#show();
  }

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

  get passing(): number {
    return this.#passage ? Math.max(this.#passage.way.seconds - this.#passage.at, 0) : 0;
  }

  get arrived(): number {
    return this.#passage ? Math.min(this.#passage.at / this.#passage.way.seconds, 1) : 1;
  }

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

  get #equipment(): string | null {
    const passage = this.#passage;
    return passage && this.arrived < CHANGE ? passage.leaves : this.setup;
  }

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

  closes(clip: string): boolean {
    let far = 0;
    this.#look(clip, (at) => {
      const [first, last] = [at(0).position, at(this.model.clips.get(clip)!.duration).position];
      far = Math.max(...first.map((p, j) => p.distanceTo(last[j])));
    });
    return far < SEAM;
  }

  get startPose(): string {
    return EXAMPLE + (this.meta.poses.stand ? "stand" : "rest");
  }

  has({ pose, clip, setup }: Partial<DebugState>): boolean {
    if (pose) return this.motion.keyOf("pose", pose) in this.poses;
    if (clip) {
      const key = this.motion.keyOf("clip", clip.name);
      return key in this.clips || this.model.clips.has(key);
    }
    return !setup || this.setups.has(setup);
  }

  shape() {
    for (const shown of Object.values(this.models)) shown?.forms?.update();
  }

  skinnedPositions(layer: string, indices?: number[] | null) {
    return model.skinnedPositions(this.model, layer, indices);
  }

  #put(key: string, frames: Played) {
    this.#extents.clear();
    const joints = this.rig.joints.map((j) => j.name);
    for (const figure of Object.values(this.models))
      figure!.clips.set(key, model.framesClip(figure!, key, joints, frames));
  }

  #forgetClips(shelf: string) {
    for (const figure of Object.values(this.models)) {
      for (const [key, clip] of figure!.clips) {
        if (!key.startsWith(shelf)) continue;
        figure!.mixer.uncacheClip(clip);
        figure!.clips.delete(key);
      }
    }
  }

  setMade() {
    this.#forgetClips(MAKING);
    const { made, madeKey } = this.#making();
    if (made) this.#put(madeKey!, made.frames);
  }

  setPose(clip: string | null, time: number, pose: Pose | null) {
    [this.#stands, this.#extent] = [null, null];
    for (const v of this.shown) this.#pose(this.models[v]!, clip, time, pose);
  }

  #pose(figure: model.Model, clip: string | null, time: number, pose: Pose | null) {
    model.setPose(figure, clip, time, pose);
    if (this.#choices.otherSide) model.setPose(figure, null, 0, this.#mirror.pose(model.currentPose(figure)));
  }

  only(variant: Variant | "none" | null, pick = false) {
    for (const [v, f] of Object.entries(this.models)) {
      f.scene.visible = variant === null ? this.compare || v === this.variant : v === variant;
    }
    const equipment = pick && this.#clear < 1 ? null : this.#equipment;
    for (const [id, group] of this.setups) group.visible = variant !== "none" && id === equipment;
  }

  showNamed(view: Partial<DebugState>, clip: string | null) {
    if (view.clip) this.applyPose(clip, view.clip.time);
    else if (view.pose) this.applyPose(null, 0, this.motion.keyOf("pose", view.pose));
    else if (view.angles) {
      this.useFrom = view.useFrom
        ? { ...view.useFrom, name: this.motion.keyOf(view.useFrom.kind, view.useFrom.name) }
        : null;
      const targets = view.hold ? this.placer.targets(view.hold, this.motion.props(view.setup)) : [];
      const held = targets.filter((h) => h.target !== "pin") as Held[];
      this.own.start(view.angles, view.rootTranslation ?? [0, 0, 0], { holds: held, reach: view.reach });
      if (view.setup !== undefined) this.showSetup(view.setup);
    }
  }

  async take(view: Partial<DebugState>, seconds = 0): Promise<boolean> {
    try {
      const clip = view.clip ? this.motion.keyOf("clip", view.clip.name) : null;
      await this.whenPlaced(clip, () => void this.pass(() => this.showNamed(view, clip), { seconds }));
      if (clip && this.clip !== clip) return false;
    } catch {
      return false;
    }
    this.own.place();
    this.restretch();
    this.repaint();
    return true;
  }

  follow(clip: string | null, time: number) {
    if (!clip || !this.clip || nameOf(clip) !== nameOf(this.clip) || this.time === time) return;
    this.applyPose(this.clip, time);
  }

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

  whenPlaced(key: string | null, then: () => void): Promise<void> {
    this.#unstep();
    if (this.#pending && this.#pending.clip === key) {
      this.#pending.then = then;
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

  unplaced(key: string): { file: Opened; clip: Clip & { frames: Played } } | null {
    const at = this.motion.fileOf(key);
    const clip = at?.file.clips.find((c) => c.name === at.name);
    return at && clip && !at.file.loaded(at.name) ? { file: at.file, clip } : null;
  }

  drop() {
    this.#unstep();
    this.#loader?.abort();
    [this.#loader, this.loading, this.#pending] = [null, null, null];
  }

  later(pose: string, then: () => void) {
    this.drop();
    this.placing = pose;
    this.#pick = setTimeout(then, STEP_PAUSE);
  }

  #unstep() {
    clearTimeout(this.#pick);
    this.placing = null;
  }

  placeable(pose: string): boolean {
    try {
      void this.poses[pose];
      return true;
    } catch (problem) {
      this.failed = { ...this.failed, poses: { ...this.failed.poses, [pose]: (problem as Error).message } };
      return false;
    }
  }

  applyPose(clip: string | null, time: number, pose: string | null = null) {
    if (pose && !this.poses[pose]) throw new Error(`unknown pose ${pose}`);
    if (clip && !this.model.clips.has(clip)) throw new Error(`unknown clip ${clip}`);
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
      this.setups.get(name)!.scale.x = this.#choices.otherSide ? -1 : 1;
    }
    this.setup = name;
    showSetup(this.setups, this.#equipment);
    this.#hooks.redraw();
  }

  placeEquipment() {
    if (this.#passage && !this.#stands) this.#show();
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
    const world = this.#choices.otherSide ? this.#mirror.world(shown) : shown;
    placeBands(group, bandsOf(props, this.meta.anchors, world));
    const clip = this.clip ? this.clips[this.clip] : null;
    const hold = clip
      ? ringHold(clip.holds ?? [], props, this.time)
      : this.pose
        ? this.poses[this.pose].hold
        : this.own.holds && (this.placer.describe(this.own.holds) as Hold);
    placeRings(group, ringsOf(props, hold, this.meta.anchors, world));
  }

  #showOwn(angles: Angles, rootTranslation: Vec3) {
    const rotations = toRotations(this.rig, this.rig.solve(angles));
    this.clip = null;
    this.pose = null;
    this.#hooks.onOwn?.();
    this.setPose(null, 0, { rotations, rootTranslation });
    this.#hooks.redraw();
    this.restretch();
  }

  putOn(setup: string | null) {
    if (!this.own.angles) return;
    this.showSetup(setup);
    this.#letGoOfWhatIsNotThere();
  }

  putBack(own: OwnSnapshot, setup: string | null) {
    const there = setup !== null && this.setups.has(setup) ? setup : null;
    if (there !== this.setup) this.showSetup(there);
    this.own.restore(own);
    this.#letGoOfWhatIsNotThere();
  }

  #letGoOfWhatIsNotThere() {
    const props = new Set(this.props().map((p) => p.id));
    const held = this.own.holds ?? [];
    const kept = held.filter(({ target: { prop } }) => !prop || prop === "floor" || props.has(prop));
    if (kept.length !== held.length) this.own.hold(kept);
  }

  setHold(name: string, on: string | null) {
    if (!this.own.angles) return;
    const anchor = this.placer.anchors.get(name);
    if (!anchor) throw new Error(`no anchor ${name}`);
    if (on !== null && !this.holdChoices(name).includes(on)) throw new Error(`${name} cannot be held on ${on}`);
    this.own.holdOn(anchor, on === null ? null : this.target(anchor, on));
  }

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

  props(): PropSpec[] {
    return this.motion.props();
  }

  holdChoices(name: string): string[] {
    const point = this.placer.anchors.get(name)?.joint !== null;
    const hand = !!this.meta.anchors[name]?.along;
    const props = this.props().filter((p) =>
      p.kind === "ring" ? hand : p.kind !== "band" && (point || p.kind === "box"),
    );
    return ["floor", ...(point ? ["pin"] : []), ...props.map((p) => p.id)];
  }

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
      if (beside) continue;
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

  currentPose(): Pose {
    return this.#stands ?? model.currentPose(this.model);
  }

  currentAngles(): Angles {
    return this.rig.anglesOf(fromRotations(this.rig, this.currentPose().rotations));
  }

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

  addSetup(name: string, props: PropSpec[]): boolean {
    if (this.loadedSetups.has(name)) return false;
    const group = propsOf(name, props, this.materials);
    this.model.scene.parent?.add(group);
    this.loadedSetups.set(name, group);
    if (!this.opened?.setups[name]) this.setups.set(name, group);
    return true;
  }

  open(opened: Opened | null) {
    this.drop();
    this.failed = { poses: {}, clips: {} };
    for (const pose of this.seen) if (pose.startsWith(FILE)) this.seen.delete(pose);
    this.#forgetClips(FILE);
    for (const clip of opened?.clips ?? []) {
      if (opened!.loaded(clip.name)) this.#put(FILE + clip.name, clip.frames);
    }
    const stage = this.model.scene.parent;
    for (const name of Object.keys(this.opened?.setups ?? {})) {
      dropProps(this.setups.get(name)!);
      this.setups.delete(name);
    }
    showSetup(this.loadedSetups, null);
    for (const [name, group] of this.loadedSetups) this.setups.set(name, group);
    for (const [name, props] of Object.entries(opened?.setups ?? {})) {
      const group = propsOf(name, props, this.materials);
      stage?.add(group);
      this.setups.set(name, group);
    }
    this.opened = opened;
  }

  #heldNow(shown: Pose): Held[] | null {
    const hold = this.clip
      ? this.clips[this.clip]?.holds?.filter((h) => h.time <= this.time + 1e-6).at(-1)?.hold
      : this.pose && this.poses[this.pose].hold;
    if (!hold) return null;
    return this.own.heldIn(hold, this.rig.world(fromRotations(this.rig, shown.rotations), shown.rootTranslation));
  }

  get cellOf(): Map<string, number> {
    return (this.#cells ??= new Map(this.meta.structures.map((x) => [x.id, x.cell])));
  }

  named(cell: number): Structure | null {
    const id = this.patchOf.get(cell)?.covering ?? this.structureOf.get(cell);
    return this.meta.structures.find((s) => s.id === id) ?? null;
  }

  cellName(cell: number): string {
    const patch = this.patchOf.get(cell);
    if (patch) return `patch ${cell}: ${patch.covering} over ${patch.deep.join(", ")}`;
    return this.structureOf.get(cell) ?? `cell ${cell}`;
  }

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

  placeGuides() {
    if (!this.#guides.size) return;
    const world = this.world(true);
    const centre = centreOfMass(this.#segments, world);
    const top = guideTop(world);
    for (const guide of this.#guides.values()) guide.place(centre, top);
  }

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
    this.#rested = took > SLOW_WORK_MS ? began + (1 + PAUSE_PER_WORK_TIME) * took : 0;
    if (worked === before) return;
    [this.worked, this.workedWhole] = [worked, whole];
    const alike = (id: string, t: number) => Math.abs((before!.work[id] ?? 0) - t) < 0.004;
    if (!worked || !before || !Object.entries(worked.work).every(([id, t]) => alike(id, t))) this.repaint();
  }

  #workNow(): [Worked, Worked] {
    const { otherSide } = this.#choices;
    const seen = (worked: Worked) =>
      otherSide ? { ...worked, work: this.#mirror.use({ drives: worked.work }).drives! } : worked;
    if (this.clip) {
      const course = this.#course(this.clip);
      return [seen(course.at(this.time)), seen(course.whole)];
    }
    const shown = this.currentPose();
    const pose = otherSide ? this.#mirror.pose(shown) : shown;
    const q = fromRotations(this.rig, pose.rotations);
    const held = this.own.angles ? (this.own.holds ?? []) : (this.#heldNow(pose) ?? []);
    const world = this.rig.world(q, pose.rootTranslation);
    const found = seen(this.#worker!.of(q, world, { held, props: this.props(), stands: !held.length }));
    return [found, found];
  }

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
    if (glass || this.#choices.mode === "xray")
      paintPalette(this.veilPalette, this.meta, { highlight, colored, copyPatches: solidOnly, glass, veil: true });
    for (const v of this.shown) this.pickers[v]!.sync(this.palette);
    this.#hooks.redraw();
  }
}

function withEfforts(meta: Meta, motion?: MotionFile): Meta {
  if (!meta.clips.some((clip) => motion?.clips?.[clip.name]?.effort)) return meta;
  const ids = new Set(meta.structures.map((s) => s.id));
  const clips = meta.clips.map((clip) => {
    const effort = motion!.clips![clip.name]?.effort;
    return effort ? { ...clip, effort: sided(effort, ids) } : clip;
  });
  return { ...meta, clips };
}

function cornersOf(box: THREE.Box3): THREE.Vector3[] {
  if (box.isEmpty()) return [];
  const { min, max } = box;
  return [0, 1, 2, 3, 4, 5, 6, 7].map(
    (i) => new THREE.Vector3(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z),
  );
}

function equipped(share: number): number {
  const s = share < CHANGE ? 1 - share / (0.7 * CHANGE) : (share - CHANGE) / (1 - CHANGE);
  return THREE.MathUtils.smoothstep(s, 0, 1);
}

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
  const veilPalette = createPaletteTexture(meta.palette);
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

  const own = body.id === "male" ? shelf : `${shelf}${body.id}/`;
  const later: FigureParts["later"] = {
    async library(figure, hears) {
      const pause = () => new Promise((done) => setTimeout(done));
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

export function pickersOf(
  renderer: THREE.WebGLRenderer,
  stage: THREE.Scene,
  { meta, figures }: Pick<FigureParts, "meta" | "figures">,
): Partial<Record<Variant, Picker>> {
  return Object.fromEntries(Object.entries(figures).map(([v, m]) => [v, createPicker(renderer, stage, m!, meta)]));
}
