// Motion files in the viewer: one opened on top of the examples, as `pipeline motion` reads it (a name in the file
// replaces the example's, `base` may name an example), its poses placed and its clips played by the reference runtime
// (`Holds.pose`, `playClip`); and the own pose saved into it, in the public form (schema/motion.schema.json).
import * as THREE from "three";
import { sided } from "./effort";
import { type Holds, type SavedHold, placesOf, turned } from "./holds";
import { type ClipPlan, type Played, faceOf, holdOf, placeAll, placeClip, planClip, playClip, reaching } from "./keys";
import type {
  Clip,
  ClipSpec,
  HoldSpec,
  HoldTarget,
  Meta,
  MotionFile,
  Pose,
  PoseSpec,
  BandProp,
  BoxProp,
  CylinderProp,
  PropSpec,
  RingProp,
  TargetSpec,
  Use,
  Vec3,
} from "./meta";
import { type Angles, type Rig, jointsNamed, toRotations } from "./rig";

/** A clip's frames as `pipeline motion` bakes them (docs/INTEGRATION.md, "Compact clip files"). */
export interface Baked {
  /** The local rotation of every joint that leaves its rest pose, a quaternion for each frame. */
  rotations: Record<string, [number, number, number, number][]>;
  rootTranslation: Vec3[];
}

/** A motion file opened in the viewer, and what the runtime makes of it. */
export interface Opened {
  name: string; // of the file
  file: MotionFile; // as it was read; saving writes it back with the own pose
  /** The file's poses in the form of the metadata's, each placed when first read. */
  poses: Record<string, Pose>;
  /** The legs of each of its poses that bend to their held feet, by thigh joint. */
  reach: Record<string, string[]>;
  /** The file's clips; the frames of each are placed (`playClip`) when first read, or by `load`. */
  clips: (Clip & { frames: Played })[];
  /** The props of the file's own setups. */
  setups: Record<string, PropSpec[]>;
  /** Poses whose limbs hang in the pipeline (`hang`), which the viewer shows by the angles written. */
  hung: Record<string, string[]>;
  /** Whether a clip's frames are placed. */
  loaded(clip: string): boolean;
  /**
   * Places a clip's frames a share at a time, the page drawn and answering between: `progress` hears the share done
   * (0 to 1). Rejects where a frame cannot be placed (kept for the next time), or when `signal` aborts (not kept).
   */
  load(clip: string, progress?: (done: number) => void, signal?: AbortSignal): Promise<void>;
}

// ---- reading

const NAME = /^[a-z][a-z0-9_]*$/;
const FACES = ["top", "bottom", "left", "right", "front", "back"];
type Check = (value: unknown, at: string) => void;

const fail = (at: string, message: string): never => {
  throw new Error(`${at}: ${message}`);
};
const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function object(known: Record<string, Check>, required: string[] = []): Check {
  return (value, at) => {
    if (!isObject(value)) return fail(at, "must be an object");
    for (const key of Object.keys(value)) if (!(key in known)) fail(at, `unknown entry '${key}'`);
    for (const key of required) if (!(key in value)) fail(at, `needs '${key}'`);
    for (const [key, check] of Object.entries(known)) if (key in value) check(value[key], `${at}/${key}`);
  };
}
const byName =
  (each: Check, least = 0): Check =>
  (value, at) => {
    if (!isObject(value)) return fail(at, "must be an object");
    if (Object.keys(value).length < least) fail(at, "is empty");
    for (const [key, v] of Object.entries(value)) {
      if (!NAME.test(key)) fail(at, `'${key}' is no name (lowercase letters, digits and _)`);
      each(v, `${at}/${key}`);
    }
  };
const list =
  (each: Check, least = 0): Check =>
  (value, at) => {
    if (!Array.isArray(value)) return fail(at, "must be a list");
    if (value.length < least) fail(at, `needs at least ${least}`);
    value.forEach((v, i) => each(v, `${at}/${i}`));
  };
const number =
  (above = -Infinity, orEqual = true): Check =>
  (v, at) => {
    if (typeof v !== "number" || !Number.isFinite(v)) fail(at, "must be a number");
    if ((v as number) < above || (!orEqual && v === above))
      fail(at, `must be ${orEqual ? "at least" : "above"} ${above}`);
  };
const name: Check = (v, at) => (typeof v === "string" && NAME.test(v)) || fail(at, "must be a name");
const flag: Check = (v, at) => typeof v === "boolean" || fail(at, "must be true or false");
const names: Check = (v, at) => {
  list(name)(v, at);
  if (new Set(v as string[]).size !== (v as string[]).length) fail(at, "names one twice");
};

const target: Check = (v, at) => {
  const pair: Check = (s, where) => (
    list(number())(s, where),
    (s as number[]).length === 2 || fail(where, "needs 2 numbers")
  );
  object({
    prop: name,
    at: number(),
    face: (f, where) => FACES.includes(f as string) || fail(where, `must be one of ${FACES.join(", ")}`),
    swing: pair,
    tilt: (d, where) => (number()(d, where), Math.abs(d as number) < 90 || fail(where, "must lie between -90 and 90")),
    pin: (p, where) => p === true || fail(where, "must be true"),
    anchor: name,
  })(v, at);
  const t = v as TargetSpec;
  const alone = t.pin || t.anchor !== undefined;
  const options = [t.at !== undefined, t.face !== undefined, t.swing !== undefined || t.tilt !== undefined];
  if (alone ? Object.keys(t).length > 1 : t.prop === undefined)
    fail(at, "is a prop (with `at`, `face` or `swing` and `tilt`), a pin or another anchor");
  if (t.prop === "pin" || options.filter(Boolean).length > 1)
    fail(at, "is a prop (with `at`, `face` or `swing` and `tilt`), a pin or another anchor");
};
const hold = byName(target, 1);
const between =
  (low: number, high: number): Check =>
  (v, at) => {
    number()(v, at);
    if ((v as number) < low || (v as number) > high) fail(at, `must lie between ${low} and ${high}`);
  };
const use = object({ drives: byName(between(0, 1)), assists: byName(between(0, 1)), holds: byName(between(0, 1)) });
const pose = object({
  angles: byName(byName(number(), 1)),
  chains: byName(byName(list(number(), 1), 1)),
  base: name,
  setup: name,
  hold,
  reach: names,
  lift: number(0),
  hang: names,
  plumb: flag,
  step: flag,
  use,
});
const key = object(
  { time: number(0), pose: name, hold, reach: names, pass: flag, hop: number(0, false), letGo: names, plumb: flag },
  ["time", "pose"],
);
const clip: Check = (v, at) => {
  const effort = byName(list(between(0, 100), 2));
  object({ setup: name, loop: flag, checkAt: list(number(0), 1), keys: list(key, 2), use, effort }, ["keys"])(v, at);
  const { use: used = {}, effort: work = {} } = v as ClipSpec;
  const named = new Set(Object.values(used).flatMap(Object.keys));
  for (const id of Object.keys(work))
    if (!named.has(id) && !named.has(id.replace(/_[rl]$/, ""))) fail(`${at}/effort`, `'${id}' is not in \`use\``);
};
const vec3: Check = (v, at) => (list(number())(v, at), (v as number[]).length === 3 || fail(at, "needs 3 numbers"));
const prop: Check = (v, at) => {
  const kind = isObject(v) && v.kind;
  const id: Check = (i, where) => (name(i, where), i !== "floor" || fail(where, "'floor' is taken"));
  const looks = { finish: name, edge: number(0, false) }; // a finish this viewer does not know is drawn plain
  if (kind === "box") {
    const size: Check = (s, where) => (vec3(s, where), list(number(0, false))(s, where));
    object({ id, kind: () => {}, at: vec3, size, ...looks }, ["id", "at", "size"])(v, at);
    const { size: sides, edge = 0 } = v as unknown as BoxProp;
    return rounds(edge, Math.min(...sides) / 2, at);
  }
  if (kind === "cylinder") {
    const axis: Check = (a, where) => ["x", "y", "z"].includes(a as string) || fail(where, "must be x, y or z");
    const sizes = { radius: number(0, false), length: number(0, false), bend: number(0, false) };
    object({ id, kind: () => {}, at: vec3, axis, ...sizes, ...looks }, ["id", "at", "axis", "radius", "length"])(v, at);
    const {
      at: [, height],
      axis: along,
      radius,
      length,
      edge = 0,
      bend,
    } = v as unknown as CylinderProp;
    rounds(edge, Math.min(radius, length / 2), at);
    const room = along === "y" ? length : Math.min(length / 2, height);
    if (bend !== undefined && !(radius < bend && bend < room))
      fail(`${at}/bend`, "must be wider than the bar is thick and leave room for its legs");
    return;
  }
  if (kind === "ring") {
    const known = {
      id,
      kind: () => {},
      at: vec3,
      strap: number(0, false),
      radius: number(0, false),
      tube: number(0, false),
      finish: name,
    };
    object(known, ["id", "at", "strap", "radius", "tube"])(v, at);
    const r = v as unknown as RingProp;
    return r.tube < r.radius || fail(at, "a ring's tube is thinner than the ring is wide (tube < radius)");
  }
  if (kind === "band") {
    const known = {
      id,
      kind: () => {},
      at: vec3,
      anchor: name,
      length: number(0, false),
      longest: number(0, false),
      radius: number(0, false),
      finish: name,
    };
    object(known, ["id", "at", "anchor", "length", "longest", "radius"])(v, at);
    const b = v as unknown as BandProp;
    return b.longest > b.length || fail(at, "a band stretches (longest > length)");
  }
  fail(at, "must be a box, a cylinder, a ring or a band");
};
// The edges and the bend of a prop fit its size (pipeline/props.py `_unfit`).
const rounds = (edge: number, most: number, at: string) => {
  if (edge > most) fail(`${at}/edge`, "is rounded by more than the prop is thin");
};
/** Metres from a point to a box or cylinder; negative inside (pipeline/props.py `Prop.distance`). */
const outside = (p: BoxProp | CylinderProp, point: Vec3) => {
  const local = point.map((v, k) => Math.abs(v - p.at[k]));
  let out: number[];
  if (p.kind === "box") out = local.map((v, k) => v - p.size[k] / 2);
  else {
    const i = "xyz".indexOf(p.axis);
    out = [Math.hypot(...local.filter((_, k) => k !== i)) - p.radius, local[i] - p.length / 2];
  }
  return Math.hypot(...out.map((v) => Math.max(v, 0))) + Math.min(Math.max(...out), 0);
};
const setup: Check = (v, at) => {
  object({ props: list(prop, 1) }, ["props"])(v, at);
  const props = (v as { props: PropSpec[] }).props;
  const solid = props.filter((p) => p.kind === "box" || p.kind === "cylinder");
  for (const band of props.filter((p) => p.kind === "band")) {
    if (Math.abs(band.at[1]) > 0.01 && !solid.some((p) => outside(p, band.at) <= 0.01))
      fail(at, `band ${band.id} is tied to a box, a cylinder or the floor: \`at\` on one`);
  }
};
const place: Check = (v, at) => {
  object({ joint: name, at: vec3, facing: vec3, region: list(name, 1), within: number(0, false) })(v, at);
  const a = v as Record<string, unknown>;
  if (a.joint === undefined && a.region === undefined) fail(at, "needs a joint or a region");
  if ((a.at !== undefined || a.facing !== undefined) && a.joint === undefined)
    fail(at, "`at` and `facing` need a joint");
  if (a.within !== undefined && (a.joint === undefined || a.region === undefined))
    fail(at, "`within` needs a joint and a region");
};
const motionFile = object({
  $schema: (v, at) => typeof v === "string" || fail(at, "must be text"),
  body: (v, at) => v === "female" || fail(at, "must be female; a file of the male body names none"),
  poses: byName(pose),
  clips: byName(clip),
  setups: byName(setup),
  anchors: byName(place),
});

/**
 * A motion file in the public form, checked for what the schema asks (entries, names and types); a mistake is named
 * with its place in the file. Poses and clips are checked further when they are used.
 */
export function checked(data: unknown): MotionFile {
  motionFile(data, "file");
  return data as MotionFile;
}

/** An example as written, to build on by `base` (`examples.written` in the pipeline). */
export interface Written {
  pose: PoseSpec;
  /** The pose as the examples ship it, to know it again among the poses. */
  shipped?: PoseSpec;
  /** What the example's hanging limbs add to its written angles, by hang target and joint. */
  hung?: Record<string, Angles>;
}

// `pipeline motion` builds on the examples as written (rig/motion/), the examples ship resolved: this is the data that
// lets a base be filled in the pipeline's way. Without it (no pipeline run yet) a base is the shipped example.
const WRITTEN: Record<string, Written> =
  Object.values(
    import.meta.glob<Record<string, Written>>("../../../build/verify/written.json", { eager: true, import: "default" }),
  )[0] ?? {};

type Specs = Record<string, PoseSpec>;
const unchanged = new WeakMap<object, boolean>();
/** What `base: name` gives: a pose of `own`, else the example, as written where `examples` hold it as shipped. */
function under(examples: Specs, own: Specs, name: string): { spec: PoseSpec; example?: Written } | undefined {
  if (own[name]) return { spec: own[name] };
  const example = WRITTEN[name];
  const shipped = examples[name];
  if (!example || (shipped && !same(shipped, example))) return shipped && { spec: shipped };
  return { spec: example.pose, example };
}
function same(spec: PoseSpec, example: Written) {
  if (!unchanged.has(spec)) unchanged.set(spec, JSON.stringify(spec) === JSON.stringify(example.shipped));
  return unchanged.get(spec)!;
}

type Hung = Record<string, Angles>;
function filled(
  examples: Specs,
  own: Specs,
  pose: string,
  spec: PoseSpec,
  above: string[],
): { spec: PoseSpec; hung: Hung } {
  if (!spec.base) return { spec, hung: {} };
  const parent = under(examples, own, spec.base);
  if (!parent) throw new Error(`pose ${pose}: base '${spec.base}' does not exist`);
  if ([pose, ...above].includes(spec.base)) throw new Error(`pose ${pose}: its base leads back to itself`);
  const { base: _, ...given } = spec;
  const from = filled(examples, own, spec.base, parent.spec, [pose, ...above]);
  // a joint, twins or chain the pose names replaces every rotation the base gives that name, in either section
  const named = new Set([...Object.keys(spec.angles ?? {}), ...Object.keys(spec.chains ?? {})]);
  const kept = <T>(section?: Record<string, T>) =>
    Object.fromEntries(Object.entries(section ?? {}).filter(([target]) => !named.has(target)));
  const angles = { ...kept(from.spec.angles), ...spec.angles };
  const chains = { ...kept(from.spec.chains), ...spec.chains };
  const out: PoseSpec = { ...from.spec, ...given };
  delete out.angles;
  delete out.chains;
  return {
    spec: { ...out, ...(Object.keys(angles).length && { angles }), ...(Object.keys(chains).length && { chains }) },
    hung: parent.example ? (parent.example.hung ?? {}) : from.hung, // an example's is relative to all it builds on
  };
}

/**
 * A pose with the entries of its `base` filled in, as `motionfile.based` in the pipeline: on a pose of `own` (a file's, which
 * replace the examples' of the same name), else on the example as written, with the angles its hanging limbs add where
 * the pose keeps the `hang`.
 */
export function based(examples: Specs, own: Specs, pose: string): PoseSpec {
  const { spec, hung } = filled(examples, own, pose, own[pose] ?? examples[pose], []);
  const hanging = (spec.hang ?? []).filter((target) => hung[target]);
  if (!hanging.length) return spec;
  const angles = { ...spec.angles };
  for (const target of hanging) {
    for (const [joint, rotations] of Object.entries(hung[target])) {
      const given = { ...angles[joint] };
      for (const [rotation, value] of Object.entries(rotations)) given[rotation] = (given[rotation] ?? 0) + value;
      angles[joint] = given;
    }
  }
  return { ...spec, angles };
}

/** The angles of a pose by each joint's own name: twins and chains spelled out, a joint given twice added up. */
export function spelled(rig: Rig, meta: Meta, spec: PoseSpec, label = "pose"): Angles {
  const out: Angles = {};
  for (const section of [spec.angles ?? {}, spec.chains ?? {}]) {
    for (const [target, rotations] of Object.entries(section)) {
      const of = jointsNamed(rig, meta, target, "", `${label}: `);
      for (const [rotation, value] of Object.entries(rotations)) {
        if (section === spec.chains && spec.angles?.[target]?.[rotation] !== undefined) {
          throw new Error(`${label}: ${target}.${rotation} is given in both angles and chains`);
        }
        const values = Array.isArray(value) ? value : of.map(() => value);
        if (values.length !== of.length) throw new Error(`${label}: ${target}.${rotation} needs ${of.length} angles`);
        of.forEach((joint, i) => {
          const { dof, driven } = rig.joints[rig.index.get(joint)!];
          if (driven || !dof.some(([name]) => name === rotation)) {
            throw new Error(`${label}: ${joint} has no rotation '${rotation}'`);
          }
          (out[joint] ??= {})[rotation] = (out[joint][rotation] ?? 0) + values[i];
        });
      }
    }
  }
  return out;
}

/**
 * The poses `names` of `own` and the examples (`based`) as `playClip` takes them: `base` filled in, twins and chains
 * spelled out. A name that is not there is left out: a key names it with its time when the clip is played.
 */
export function resolved(
  rig: Rig,
  meta: Meta,
  examples: Specs,
  own: Specs,
  setups: Record<string, { props: PropSpec[] }>,
  names: Iterable<string>,
): Record<string, PoseSpec> {
  const out: Record<string, PoseSpec> = {};
  for (const pose of new Set(names)) {
    if (!own[pose] && !examples[pose]) continue;
    const spec = based(examples, own, pose);
    if (spec.setup && !setups[spec.setup]) throw new Error(`pose ${pose}: no setup '${spec.setup}'`);
    const { setup, hold, reach, lift, plumb } = spec;
    out[pose] = { setup, hold, reach, lift, plumb, angles: spelled(rig, meta, spec, `pose ${pose}`) };
  }
  return out;
}

const idsOf = (meta: Meta) => new Set(meta.structures.map((s) => s.id));

// The muscles in use as the metadata has them: each side by its own id.
function useOf(ids: ReadonlySet<string>, use: Use): Use {
  return Object.fromEntries(Object.entries(use).map(([role, muscles]) => [role, sided(muscles, ids)]));
}

// A clip of a motion file in the form of the metadata's, but for its frames.
function clipOf(ids: ReadonlySet<string>, name: string, spec: ClipSpec, holds: Played["holds"]): Clip {
  return {
    name,
    duration: spec.keys.at(-1)!.time,
    loop: spec.loop ?? false,
    ...(spec.setup && { setup: spec.setup }),
    ...(holds.length && { holds }),
    ...(spec.use && { use: useOf(ids, spec.use) }),
    ...(spec.effort && { effort: sided(spec.effort, ids) }),
  };
}

/** A clip of `motion` (its poses resolved) played by `playClip`, in the form of the metadata's clips. */
export function played(
  rig: Rig,
  holds: Holds,
  meta: Meta,
  motion: MotionFile,
  clip: string,
): Clip & { frames: Played } {
  const frames = playClip(rig, holds, meta, motion, clip);
  return { ...clipOf(idsOf(meta), clip, motion.clips![clip], frames.holds), frames };
}

/**
 * A motion file (`data`, parsed JSON) opened on top of `examples`: its poses placed by their holds, `lift` and
 * `reach` (`Holds.pose`), its clips played (`playClip`). `hang` is the pipeline's: such a limb keeps the angles
 * written (`hung`). `baked` gives a clip's frames where they are baked already: `load` takes them and places none.
 * Throws, naming the place, where the file or what it asks for cannot be shown.
 */
export function open(
  rig: Rig,
  holds: Holds,
  meta: Meta,
  examples: MotionFile,
  data: unknown,
  name: string,
  baked: (clip: string) => Promise<Baked | null> = async () => null,
): Opened {
  const file = checked(data);
  const [shipped, written] = [examples.poses ?? {}, file.poses ?? {}];
  const setups = { ...examples.setups, ...file.setups };
  const keyed = Object.values(file.clips ?? {}).flatMap((c) => c.keys.map((k) => k.pose));
  const mine = Object.keys(written);
  const motion: MotionFile = {
    poses: resolved(rig, meta, shipped, written, setups, [...mine, ...keyed]),
    clips: file.clips,
    setups,
    ...(file.anchors && { anchors: file.anchors }),
  };
  const places = placesOf(rig, meta, file.anchors);
  holds.define(places);
  const anchors = { ...meta.anchors, ...places };
  const hung: Record<string, string[]> = {};
  for (const pose of mine) {
    const { hang } = based(shipped, written, pose);
    if (hang) hung[pose] = hang;
  }
  const resolvedPoses = motion.poses!;
  const ids = idsOf(meta);

  // what a pose holds and which limbs reach are checked at once; where it is placed, when it is first read
  const placed: Record<string, Pose> = {};
  const reach: Record<string, string[]> = {};
  for (const pose of mine) {
    const spec = resolvedPoses[pose];
    const where = `pose ${pose}`;
    const shown = spec.hold && holdOf(spec.hold, spec.setup ? setups[spec.setup].props : [], anchors);
    if (shown && spec.lift)
      throw new Error(`${where}: \`lift\` belongs to the floor rule; with \`hold\` it means nothing`);
    const legs = spec.reach ? reaching(holds, spec.reach, shown, where, false) : [];
    reach[pose] = legs;
    lazily(placed, pose, () => {
      holds.define(places);
      const q = rig.solve(spec.angles ?? {});
      const at = holds.pose(q, shown ?? {}, spec.lift ?? 0, legs, spec.plumb);
      return {
        rotations: toRotations(rig, at.rotations ?? turned(q, at.turn)),
        rootTranslation: at.root,
        ...(spec.setup && { setup: spec.setup }),
        ...(shown && { hold: shown }),
        ...(written[pose].use && { use: useOf(ids, written[pose].use) }),
      };
    });
  }

  // a clip is checked at once and its frames placed when it is first played: `load` shares the work out
  const placements = new Map<string, { plan: ClipPlan; frames: Once<Played> }>();
  const clips = Object.keys(file.clips ?? {}).map((clip) => {
    const plan = planClip(rig, holds, meta, motion, clip);
    const out = clipOf(ids, clip, file.clips![clip], plan.holds) as Clip & { frames: Played };
    placements.set(clip, { plan, frames: lazily(out, "frames", () => placeAll(holds, plan)) });
    return out;
  });
  const own = Object.fromEntries(Object.entries(file.setups ?? {}).map(([setup, { props }]) => [setup, props]));
  return {
    name,
    file,
    poses: placed,
    reach,
    clips,
    setups: own,
    hung,
    loaded: (clip) => !!placements.get(clip)?.frames.made,
    load: async (clip, progress, signal) => {
      const placement = placements.get(clip);
      if (!placement) throw new Error(`no clip ${clip} in ${name}`);
      const { plan, frames } = placement;
      const made = frames.made ? null : await baked(clip);
      signal?.throwIfAborted();
      if (made?.rootTranslation.length === plan.times.length) frames.keep(asPlayed(rig, plan, made));
      return placeShared(holds, plan, frames, progress, signal);
    },
  };
}

// Baked frames as `placeClip` returns those it places: a joint they do not name rests.
function asPlayed(rig: Rig, plan: ClipPlan, { rotations, rootTranslation }: Baked): Played {
  const turns = rig.joints.map(({ name }) => rotations[name]);
  return {
    times: plan.times,
    rotations: plan.times.map((_, f) => turns.map((q) => new THREE.Quaternion(...(q?.[f] ?? [0, 0, 0, 1])))),
    rootTranslation,
    holds: plan.holds,
    reach: plan.reach,
  };
}

const SLICE = 40; // ms of placing frames between two of the page's turns: input stays answered within a tenth of a second

// What `make` gives, made when first read and kept; a failure is kept too, and thrown at every read.
class Once<T> {
  #kept: { value: T } | { problem: unknown } | undefined;
  readonly #make: () => T;

  constructor(make: () => T) {
    this.#make = make;
  }

  get value(): T {
    if (!this.#kept) {
      try {
        this.keep(this.#make());
      } catch (problem) {
        this.fail(problem);
      }
    }
    this.check();
    return (this.#kept as { value: T }).value;
  }

  get made(): boolean {
    return !!this.#kept && "value" in this.#kept;
  }

  keep(value: T) {
    this.#kept = { value };
  }

  fail(problem: unknown) {
    this.#kept = { problem };
  }

  /** Throws the failure kept, if one is. */
  check() {
    if (this.#kept && "problem" in this.#kept) throw this.#kept.problem;
  }
}

// `record[name]` read from a `Once` of `make`.
function lazily<T>(record: object, name: string, make: () => T): Once<T> {
  const once = new Once(make);
  Object.defineProperty(record, name, { enumerable: true, configurable: true, get: () => once.value });
  return once;
}

// A clip's frames placed a share at a time and kept in `frames`; a failure is kept too, unless `signal` aborted.
async function placeShared(
  holds: Holds,
  plan: ClipPlan,
  frames: Once<Played>,
  progress?: (done: number) => void,
  signal?: AbortSignal,
): Promise<void> {
  frames.check();
  if (frames.made) return;
  const steps = placeClip(holds, plan);
  const total = plan.times.length;
  let slice = performance.now();
  try {
    for (;;) {
      const step = steps.next();
      if (step.done) {
        frames.keep(step.value);
        break;
      }
      if (performance.now() - slice >= SLICE) {
        progress?.(step.value / total);
        await new Promise((resolve) => setTimeout(resolve, 0)); // the page draws and takes input
        signal?.throwIfAborted();
        slice = performance.now();
      }
    }
  } catch (problem) {
    if (!signal?.aborted) frames.fail(problem);
    throw problem;
  }
  progress?.(1);
}

// ---- saving

/** What the viewer saves of the own pose. `hold` as the debug state keeps it, `reach` by thigh joint. */
export interface Own {
  angles: Angles;
  setup: string | null;
  hold: SavedHold | null;
  reach: string[];
}

const round = (v: number, step: number) => Math.round(v / step) * step;
const metres = (v: number) => Math.round(v * 1e4) / 1e4 + 0; // to 0.1 mm, without a -0

/** The holds `holdSpec` writes: the own pose's, or as the metadata gives them (what `holdOf` reads). */
type Kept = Record<string, SavedHold[string] | HoldTarget>;

// A held place as a motion file writes it; a point without a prop is a pin, kept where the anchor was.
function targetSpec(held: Kept[string], props: PropSpec[]): TargetSpec {
  if (held.kind === "body") return { anchor: held.anchor };
  if (held.kind === "pin") return { pin: true };
  const entry: SavedHold[string] = held;
  if (!entry.prop) return { pin: true };
  if (entry.prop === "floor") return { prop: "floor" };
  const prop = props.find((p) => p.id === entry.prop);
  if (!prop) throw new Error(`no prop ${entry.prop} on stage`);
  if (prop.kind === "ring") {
    const swing: [number, number] = [metres(entry.point[0] - prop.at[0]), metres(entry.point[2] - prop.at[2])];
    return { prop: prop.id, ...((swing[0] || swing[1]) && { swing }), ...(entry.tilt && { tilt: entry.tilt }) };
  }
  if (prop.kind === "cylinder") {
    const i = "xyz".indexOf(prop.axis);
    return entry.kind === "line" ? { prop: prop.id } : { prop: prop.id, at: metres(entry.point[i] - prop.at[i]) };
  }
  const face = faceOf(entry.normal!);
  return face === "top" ? { prop: prop.id } : { prop: prop.id, face };
}

/**
 * A hold as a motion file writes it: by anchor, twins held alike as one entry without `_r` or `_l`. The one writer of
 * a hold: a saved file keeps its `HoldSpec` as JSON, and the Joints tab's copy sets it as YAML (`poseSpec` in debug.ts).
 */
export function holdSpec(hold: Kept, props: PropSpec[]): HoldSpec {
  const written = Object.fromEntries(Object.entries(hold).map(([anchor, entry]) => [anchor, targetSpec(entry, props)]));
  const out: HoldSpec = {};
  for (const [anchor, spec] of Object.entries(written)) {
    const pair = anchor.match(/^(.*)_([rl])$/);
    const twin = pair && written[`${pair[1]}_${pair[2] === "r" ? "l" : "r"}`];
    if (!pair || !twin || JSON.stringify(twin) !== JSON.stringify(spec)) out[anchor] = spec;
    else if (pair[2] === "r") out[pair[1]] = spec;
  }
  return out;
}

/** Names of joints or anchors as a motion file writes them (`reach`, `letGo`): both twins as one. */
export function legsSpec(reach: string[]): string[] {
  const out: string[] = [];
  for (const thigh of reach) {
    const pair = thigh.match(/^(.*)_([rl])$/);
    const both = pair && reach.includes(`${pair[1]}_${pair[2] === "r" ? "l" : "r"}`);
    if (!both) out.push(thigh);
    else if (!out.includes(pair[1])) out.push(pair[1]);
  }
  return out;
}

/**
 * `file` with the own pose in it as `name` (a pose of that name is replaced in its place): every joint by its own
 * name, angles to 0.01°, and the setup, hold and legs that reach it keeps, with the muscles in use of the one replaced.
 * `props` are those of its setup.
 */
export function withPose(file: MotionFile | null, name: string, own: Own, props: PropSpec[]): MotionFile {
  const { use } = file?.poses?.[name] ?? {};
  return { ...file, poses: { ...file?.poses, [name]: { ...poseOf(own, props), ...(use && { use }) } } };
}

/** The own pose as a motion file writes it (`withPose`). */
export function poseOf(own: Own, props: PropSpec[]): PoseSpec {
  const angles: Angles = {};
  for (const [joint, a] of Object.entries(own.angles)) {
    const kept = Object.entries(a)
      .map(([dof, v]) => [dof, round(v, 0.01)] as const)
      .filter(([, v]) => v !== 0)
      .map(([dof, v]) => [dof, Number(v.toFixed(2))]);
    if (kept.length) angles[joint] = Object.fromEntries(kept);
  }
  const hold = own.hold && holdSpec(own.hold, props);
  const pose: PoseSpec = {
    ...(own.setup && { setup: own.setup }),
    ...(hold && Object.keys(hold).length && { hold }),
    ...(own.reach.length && { reach: legsSpec(own.reach) }),
    ...(Object.keys(angles).length && { angles }),
  };
  return pose;
}

/** JSON with two spaces, an object or list that holds no other on one line. */
export function formatFile(file: MotionFile): string {
  return (
    JSON.stringify(file, null, 2).replace(/[[{][^[\]{}]*[\]}]/g, (inner) =>
      inner
        .replace(/\s*\n\s*/g, " ")
        .replace(/^([[{]) /, "$1")
        .replace(/ ([\]}])$/, "$1"),
    ) + "\n"
  );
}
