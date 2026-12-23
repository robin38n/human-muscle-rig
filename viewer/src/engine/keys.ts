// A clip from its keys, as a motion file writes it: the frames `Motion.sample` in pipeline/pose.py gives (`sample`),
// placed on their holds or the floor as `place_clip` in pipeline/anchors.py does (`playClip`). Checked against
// them (keys.test.ts).
import * as THREE from "three";
import { type HeldClip, type Plumb, type Reach, clipFrames } from "./clipframes";
import { type Holds, type Placement, placesOf, turned } from "./holds";
import { subtree } from "./limbs";
import type { Hold, HoldSpec, HoldTarget, KeySpec, Meta, MotionFile, PropSpec, TargetSpec, Vec3 } from "./meta";
import type { Rig } from "./rig";
import { ringGrip } from "./rings";

export const FPS = 30; // frames per second of a baked clip

type Q = [number, number, number, number];

/** The local rotations of a pose (one per joint, as `Rig.solve` gives them) and the height of its lowest point. */
export interface KeyPose {
  rotations: THREE.Quaternion[];
  lift?: number;
}

export interface Frames {
  times: number[];
  rotations: THREE.Quaternion[][];
  lift: number[];
}

// as pose.slerp: the shorter way round, and a straight line where the two are (nearly) the same
function slerp(a: Q, b: Q, t: number): Q {
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = dot < 0 ? -1 : 1;
  const theta = Math.acos(Math.min(1, Math.max(0, Math.abs(dot))));
  const near = theta < 1e-5;
  const s = near ? 1 : Math.sin(theta);
  const wa = Math.sin((1 - t) * theta);
  const wb = Math.sin(t * theta);
  const out = a.map((v, i) => (near ? v + t * (sign * b[i] - v) : (wa * v + wb * sign * b[i]) / s)) as Q;
  const length = Math.sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
  return out.map((v) => v / length) as Q;
}

const slerpAll = (a: Q[], b: Q[], t: number) => a.map((q, j) => slerp(q, b[j], t));

// as pose._through: Catmull-Rom through the keys first..last in Barry and Goldman's form, with slerps for lines
function through(poses: Q[][], times: number[], k: number, first: number, last: number, t: number): Q[] {
  const [p1, p2, t1, t2] = [poses[k], poses[k + 1], times[k], times[k + 1]];
  const [p0, t0] = k > first ? [poses[k - 1], times[k - 1]] : [p1, 2 * t1 - t2];
  const [p3, t3] = k + 1 < last ? [poses[k + 2], times[k + 2]] : [p2, 2 * t2 - t1];
  const a1 = slerpAll(p0, p1, (t - t0) / (t1 - t0));
  const a2 = slerpAll(p1, p2, (t - t1) / (t2 - t1));
  const a3 = slerpAll(p2, p3, (t - t2) / (t3 - t2));
  const b1 = slerpAll(a1, a2, (t - t0) / (t2 - t0));
  const b2 = slerpAll(a2, a3, (t - t1) / (t3 - t1));
  return slerpAll(b1, b2, (t - t1) / (t2 - t1));
}

const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));
/** Numbers of `values` that are at most `x`: numpy's searchsorted(values, x, side="right"). */
const upTo = (values: number[], x: number) => values.filter((v) => v <= x).length;
// Python's round: halves go to the even number
const round = (x: number) => {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r;
};

/**
 * The frames of a clip: `keys` (as a motion file writes them; each `pose` is a name in `poses`) at `fps` frames per
 * second, frame i at i / fps for i = 0 .. round(duration · fps). From a key that stops to the next every joint is
 * slerped with the ease `u = s² (3 − 2s)`. Keys written with `pass` between two that stop share one eased clock, and
 * the joints follow a Catmull-Rom curve through them. The lift is linear between the two keys round the clock's time,
 * plus the later key's `hop` as a parabola in the time between them. `label` names the clip in errors. The keys are
 * checked at once, the rotations and lifts worked out when first read: a clip whose frames lie baked needs only its times.
 */
export function sample(keys: KeySpec[], poses: Record<string, KeyPose>, fps = FPS, label = "clip"): Frames {
  const at = keys.map((key) => key.time);
  if (keys.length < 2 || at[0] !== 0 || at.some((time, k) => k && time <= at[k - 1])) {
    throw new Error(`${label}: the keys begin at 0 s and follow each other in time`);
  }
  const missing = keys.filter((key) => !(key.pose in poses)).map((key) => `'${key.pose}' at ${key.time} s`);
  if (missing.length) throw new Error(`${label}: no pose ${missing.join(", ")}`);
  const stops = keys.flatMap((key, k) => (key.pass ? [] : [k]));
  if (stops[0] !== 0 || stops.at(-1) !== keys.length - 1) {
    throw new Error(`${label}: the motion stops at its first and last key; they cannot pass`);
  }
  const times = Array.from({ length: round(at[at.length - 1] * fps) + 1 }, (_, f) => f / fps);
  let made: Omit<Frames, "times"> | undefined;
  const sampled = () => (made ??= between(keys, poses, at, stops, times));
  return {
    times,
    get rotations() {
      return sampled().rotations;
    },
    get lift() {
      return sampled().lift;
    },
  };
}

// The rotations and the lift at each of `times` of the keys at `at`, those of `stops` stopping.
function between(keys: KeySpec[], poses: Record<string, KeyPose>, at: number[], stops: number[], times: number[]) {
  const stopAt = stops.map((k) => at[k]);
  const local = keys.map((key) => poses[key.pose].rotations.map((q) => [q.x, q.y, q.z, q.w] as Q));
  const lifts = keys.map((key) => poses[key.pose].lift ?? 0);
  const frames: Omit<Frames, "times"> = { rotations: [], lift: [] };
  for (const t of times) {
    const run = clamp(upTo(stopAt, t) - 1, 0, stops.length - 2);
    const [a, b] = [stops[run], stops[run + 1]];
    const s = clamp((t - at[a]) / (at[b] - at[a]), 0, 1);
    const u = s * s * (3 - 2 * s); // ease in and out
    let [k, v, q] = [a, u, null as Q[] | null];
    if (b === a + 1) {
      q = slerpAll(local[a], local[a + 1], u);
    } else {
      const clock = at[a] + u * (at[b] - at[a]);
      k = a + clamp(upTo(at.slice(a, b + 1), clock) - 1, 0, b - a - 1);
      v = (clock - at[k]) / (at[k + 1] - at[k]);
      q = through(local, at, k, a, b, clock);
    }
    // a hop is a throw: a parabola in time
    const h = clamp((t - at[k]) / (at[k + 1] - at[k]), 0, 1);
    frames.rotations.push(q.map((r) => new THREE.Quaternion(...r)));
    frames.lift.push((1 - v) * lifts[k] + v * lifts[k + 1] + (keys[k + 1].hop ?? 0) * 4 * h * (1 - h));
  }
  return frames;
}

const FACES: Record<string, [number, number]> = {
  top: [1, 1],
  bottom: [1, -1],
  left: [0, 1],
  right: [0, -1],
  front: [2, 1],
  back: [2, -1],
}; // a face of a box: the axis it looks along and the sign

/** The face of a box that a plane's unit normal looks out of: `FACES` the other way round. */
export function faceOf(normal: Vec3): string {
  const size = normal.map(Math.abs);
  const axis = size.indexOf(Math.max(...size));
  const sign = normal[axis] > 0 ? 1 : -1;
  return Object.keys(FACES).find((face) => FACES[face][0] === axis && FACES[face][1] === sign)!;
}

/** Where a target of a motion file holds its anchor, in the form of the metadata (docs/INTEGRATION.md). */
function targetOf(written: TargetSpec, props: PropSpec[]): HoldTarget {
  if (written.pin) return { kind: "pin" };
  const { at, face } = written;
  const prop = written.prop!;
  if (prop === "floor") return { kind: "plane", prop, point: [0, 0, 0], normal: [0, 1, 0] };
  const p = props.find((candidate) => candidate.id === prop);
  if (!p) throw new Error(`no prop ${prop}`);
  if (p.kind === "band") throw new Error(`${prop} is a band: it holds nothing, and its end is its own \`anchor\``);
  if (p.kind === "ring") {
    if (at !== undefined || face !== undefined)
      throw new Error(`${prop} is a ring: a hold on it takes \`swing\` and \`tilt\``);
    return { kind: "point", prop, point: ringGrip(p, written.swing, written.tilt), tilt: written.tilt ?? 0 };
  }
  if (written.swing !== undefined || written.tilt !== undefined)
    throw new Error(`${prop} is a ${p.kind}: \`swing\` and \`tilt\` belong to a ring`);
  const unit = (i: number, sign = 1) => [0, 1, 2].map((k) => (k === i ? sign : 0)) as Vec3;
  const along = (d: Vec3, s: number) => p.at.map((v, k) => v + s * d[k]) as Vec3;
  if (p.kind === "cylinder") {
    const axis = unit("xyz".indexOf(p.axis!));
    return at === undefined
      ? { kind: "line", prop, point: p.at, axis }
      : { kind: "point", prop, point: along(axis, at) };
  }
  const [i, sign] = FACES[face ?? "top"];
  const normal = unit(i, sign);
  return { kind: "plane", prop, point: along(normal, p.size![i] / 2), normal };
}

/**
 * A hold of a motion file in the form of the metadata: an anchor named without its side stands for both twins, and so
 * does a place of the body it is held on (`anchor`), each twin on the side of the anchor held on it. `holdSpec`
 * (motionfile.ts) writes the form back; motionfile.test.ts holds the two to each other.
 */
export function holdOf(spec: HoldSpec, props: PropSpec[], anchors: Meta["anchors"]): Hold {
  const out: Hold = {};
  for (const [name, written] of Object.entries(spec)) {
    for (const anchor of name in anchors ? [name] : [`${name}_r`, `${name}_l`]) {
      if (written.anchor === undefined) {
        out[anchor] = targetOf(written, props);
        continue;
      }
      const on = written.anchor in anchors ? written.anchor : written.anchor + (anchor.match(/_[rl]$/)?.[0] ?? "");
      if (!(on in anchors)) throw new Error(`no anchor ${written.anchor} to hold ${anchor} on`);
      out[anchor] = { kind: "body", anchor: on };
    }
  }
  const onRings = Object.entries(out).filter(([, t]) => t.kind === "point" && t.tilt !== undefined);
  for (const [anchor, target] of onRings) {
    if (!anchors[anchor]?.along)
      throw new Error(`${anchor}: a ring is held by a hand, by palm, false_grip or palm_heel`);
    const twice = onRings.filter(([, t]) => (t as { prop: string }).prop === (target as { prop: string }).prop);
    if (twice.length > 1) throw new Error(`a ring holds one hand, not ${twice.map(([a]) => a).join(" and ")}`);
  }
  return out;
}

/** The legs and arms a pose or key bends to what it holds, by thigh and upper arm joint: a twin stands for both. */
export function reachOf(written: string[] | undefined, rig: Pick<Rig, "index">): string[] {
  return (written ?? []).flatMap((name) => (rig.index.has(name) ? [name] : [`${name}_r`, `${name}_l`]));
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/**
 * The legs and arms `reach` names, checked as the pipeline's `_reaching` does: legs whose heel and ball `hold` holds,
 * and arms (by the upper arm, the joint the shoulder rhythm drives) with one held anchor on the hand, the places of a
 * motion file among them (`Holds.define`). A pose shown by itself (`held` false) bends only the limbs whose places are
 * held, and needs no hold for the others.
 */
export function reaching(
  holds: Holds,
  written: string[],
  hold: Hold | undefined,
  where: string,
  held = true,
): string[] {
  const { rig, limbs } = holds;
  const anchors = Object.keys(hold ?? {}).flatMap((name) => holds.anchors.get(name) ?? []);
  const out: string[] = [];
  for (const name of written) {
    const joints = reachOf([name], rig);
    if (!joints.every((joint) => rig.index.has(joint))) throw new Error(`${where}: reach names no joint '${name}'`);
    for (const joint of joints) {
      const side = joint.slice(-2);
      if (limbs.isArm(joint)) {
        if (held && !limbs.canReach(joint, anchors)) {
          const own = limbs.holding(joint, anchors).map((a) => a.name);
          throw new Error(
            `${where}: ${joint} reaches, so one anchor of its hand needs a hold, not [${own.sort().join(", ")}]`,
          );
        }
        out.push(joint);
        continue;
      }
      const below = subtree(rig, rig.index.get(joint)!);
      const feet = ["heel", "ball"].map((part) => holds.anchors.get(`${part}${side}`)?.joint);
      if (feet.some((foot) => foot === undefined || foot === null || !below.has(foot))) {
        throw new Error(
          `${where}: reach takes legs and arms (${limbs.arm ?? "none"}), and ${joint} has no heel and ball below it`,
        );
      }
      if (held && !limbs.canReach(joint, anchors)) {
        throw new Error(`${where}: ${joint} reaches, so heel${side} and ball${side} need a hold`);
      }
      out.push(joint);
    }
  }
  return out;
}

/** The rotations of a pose of a motion file, from its angles: it must need nothing else (no `base`, `chains`). */
export function solvePose(rig: Rig, motion: MotionFile, name: string): KeyPose {
  const spec = motion.poses?.[name];
  if (!spec) throw new Error(`no pose ${name}`);
  if (spec.base || spec.chains) throw new Error(`pose ${name}: needs \`base\` and \`chains\` resolved first`);
  return { rotations: rig.solve(spec.angles ?? {}), lift: spec.lift ?? 0 };
}

export interface Played {
  times: number[];
  /** Local rotations of every frame, the root's turned and the legs that reach bent where the clip has holds. */
  rotations: THREE.Quaternion[][];
  rootTranslation: Vec3[];
  /** What keeps the frames in place, each from `time`, in the form of the metadata's clips; empty on the floor. */
  holds: { time: number; hold: Hold }[];
  /** The legs that reach, by thigh joint, each from `time`; empty where none does. */
  reach: { time: number; reach: string[] }[];
}

/**
 * Every frame of a clip of a motion file, placed: each key's pose from its angles (`Rig.solve`), sampled as above, then
 * set on the holds of its keys with the legs that reach (`clipFrames`), or else on the floor `lift` above it. A key
 * takes the `hold` and `reach` written with it, else its pose's, else the one before; they apply from its time on.
 * `hang` is not solved here: a pose that writes it is taken by its angles.
 */
export function playClip(rig: Rig, holds: Holds, meta: Meta, motion: MotionFile, name: string, fps = FPS): Played {
  return placeAll(holds, planClip(rig, holds, meta, motion, name, fps));
}

/** Every frame of a plan placed at once, where `placeClip` places them one at a time. */
export function placeAll(holds: Holds, plan: ClipPlan): Played {
  const steps = placeClip(holds, plan);
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

/** What `playClip` works out and checks before it places a frame: the frames sampled, with their holds and legs. */
export interface ClipPlan extends HeldClip {
  times: number[];
  places: ReturnType<typeof placesOf>; // the file's own anchors
  reach: Reach;
  fps: number;
  keys: number[]; // the times of the keys: a limb let go eases out its bend up to the next
  plumb: Plumb; // the keys that stop and whether gravity places each; empty where none is
  props: PropSpec[]; // of the clip's setup: rings that move between keys
}

/** A clip of a motion file up to placing its frames (`playClip`); throws where the file does not hold together. */
export function planClip(rig: Rig, holds: Holds, meta: Meta, motion: MotionFile, name: string, fps = FPS): ClipPlan {
  const clip = motion.clips?.[name];
  if (!clip) throw new Error(`no clip ${name}`);
  const label = `clip ${name}`;
  if (clip.setup && !motion.setups?.[clip.setup]) throw new Error(`${label}: no setup '${clip.setup}'`);
  const names = [...new Set(clip.keys.map((key) => key.pose))];
  const poses = Object.fromEntries(
    names.filter((pose) => motion.poses?.[pose]).map((pose) => [pose, solvePose(rig, motion, pose)]),
  );
  const frames = sample(clip.keys, poses, fps, label);
  const props = clip.setup ? motion.setups![clip.setup].props : [];
  const places = placesOf(rig, meta, motion.anchors);
  holds.define(places);
  const anchors = { ...meta.anchors, ...places };
  const timeline: { time: number; hold: Hold }[] = [];
  const reach: { time: number; reach: string[] }[] = [];
  let now: string[] = [];
  let atKey: Hold | undefined; // the hold at the latest key, before what it lets go of
  for (const [k, key] of clip.keys.entries()) {
    const pose = motion.poses![key.pose];
    if (pose.setup !== undefined && pose.setup !== clip.setup) {
      throw new Error(`${label}: pose ${key.pose} belongs to the setup '${pose.setup}'`);
    }
    const where = `${label} at ${key.time} s`;
    const written = key.hold ?? pose.hold ?? undefined;
    if (written) {
      let hold = holdOf(written, props, anchors);
      const before = timeline.at(-1)?.hold;
      // a key that takes its pose's hold keeps the pins of the hold before
      if (!key.hold && before) {
        const kept = ([a, t]: [string, HoldTarget]): [string, HoldTarget] => [
          a,
          t.kind !== "body" && before[a]?.kind === "pin" ? before[a] : t,
        ];
        hold = Object.fromEntries(Object.entries(hold).map(kept));
      }
      // a key's own hold that pins and begins holding (the first key's, or the first after a flight) begins after its
      // pose's, which places the frame
      const landing = !holding(timeline.at(-1)?.hold);
      const flown = landing && timeline.length > 0;
      if (landing && key.hold && pose.hold && Object.values(hold).some((t) => t.kind === "pin")) {
        const own = holdOf(pose.hold, props, anchors);
        if (!same(own, hold)) timeline.push({ time: key.time, hold: own });
      }
      if (!timeline.length || !same(hold, settled(timeline.at(-1)!.hold))) {
        timeline.push({
          time: key.time,
          hold: moved(hold, timeline.at(-1)?.hold ?? {}, k ? clip.keys[k - 1].time : key.time),
        });
      }
      const placing = timeline.filter((h) => h.time === key.time).flatMap((h) => Object.values(h.hold));
      if (flown && holding(hold) && placing.every((t) => t.kind === "pin" || t.kind === "body")) {
        throw new Error(`${where}: comes down on pins alone, which nothing places; hold on a target`);
      }
      atKey = hold;
    }
    const legs = key.reach ?? pose.reach;
    if (legs) now = reaching(holds, legs, atKey, where);
    if (!reach.length || !same(now, reach.at(-1)!.reach)) reach.push({ time: key.time, reach: now });
    if (key.letGo) timeline.push(letGo(key, k === clip.keys.length - 1, timeline.at(-1)?.hold ?? {}, anchors, where));
  }
  if (timeline.length && !holding(timeline.at(-1)!.hold)) {
    throw new Error(`${label}: flies to its end; a later key has to take a hold`);
  }
  const onRings = (hold: Hold) =>
    Object.fromEntries(
      Object.entries(hold).flatMap(([a, t]) => (t.kind === "point" && t.tilt !== undefined ? [[a, t.prop]] : [])),
    );
  const changed = timeline.find((h) => !same(onRings(h.hold), onRings(timeline[0].hold)));
  if (changed) {
    throw new Error(
      `${label} at ${changed.time} s: a ring is held from the first key to the last, by one hand; letting it go or taking it would leave it to swing`,
    );
  }
  if (timeline.length) {
    if (timeline[0].time !== 0) throw new Error(`${label}: a clip with holds needs one from its first key on`);
    if (clip.keys.some((key) => key.hop || motion.poses![key.pose].lift)) {
      throw new Error(`${label}: \`hop\` and \`lift\` belong to the floor rule; with holds they mean nothing`);
    }
  }
  const legs = reach.some((entry) => entry.reach.length) ? reach : [];
  const keys = clip.keys.map((key) => key.time);
  // the keys that stop, each placed by gravity as written with it, else as its pose has it; a key passed is not at rest
  const stops = clip.keys.flatMap((key) => {
    if (!key.pass) return [{ time: key.time, plumb: !!(key.plumb ?? motion.poses![key.pose].plumb) }];
    if (key.plumb)
      throw new Error(`${label} at ${key.time} s: a key passed is not at rest, and plumb places one that is`);
    return [];
  });
  const plumb = stops.some((stop) => stop.plumb) ? stops : [];
  if (plumb.length && !timeline.length) {
    throw new Error(`${label}: plumb needs a hold: it turns the figure about the axis its holds leave free`);
  }
  const { times } = frames;
  return {
    times,
    get rotations() {
      return frames.rotations;
    },
    get lift() {
      return frames.lift;
    },
    ...{ holds: timeline, reach: legs, places, fps, keys, plumb, props },
  };
}

/** Whether a hold holds the figure: an anchor on a target or a pin, not only places of the body on each other. */
const holding = (hold?: Hold) => !!hold && Object.values(hold).some((t) => t.kind !== "body");

/**
 * The hold of a clip from `key` on: `held` without the anchors the key lets go of; `last`: whether it is the last key.
 * Where it holds nothing, the figure flies from the key's frame until a later key takes a hold.
 */
function letGo(key: KeySpec, last: boolean, held: Hold, anchors: Meta["anchors"], where: string) {
  const names = key.letGo!.flatMap((n) => (n in anchors ? [n] : [`${n}_r`, `${n}_l`]));
  const missing = names.find((a) => !(a in held));
  if (missing) throw new Error(`${where}: lets go of ${missing}, which it does not hold`);
  if (last) throw new Error(`${where}: lets go at the last key; a later key has to follow`);
  return {
    time: key.time,
    hold: Object.fromEntries(Object.entries(settled(held)).filter(([a]) => !names.includes(a))),
  };
}

/** A hold without its rings' `from`: where it holds them once they have moved (pipeline/anchors.py `_settled`). */
const settled = (hold: Hold): Hold =>
  Object.fromEntries(
    Object.entries(hold).map(([a, t]) => {
      if (t.kind !== "point" || t.from === undefined) return [a, t];
      const { from: _, ...rest } = t;
      return [a, rest];
    }),
  );

/**
 * `hold` with `from` (seconds: `since`, the key before) on the entries of the rings that the same anchor holds in the
 * hold `before` at another place or tilt: the ring moves from there to here between the keys (engine/rings.ts).
 */
function moved(hold: Hold, before: Hold, since: number): Hold {
  return Object.fromEntries(
    Object.entries(hold).map(([a, t]) => {
      const was = before[a];
      const moves =
        t.kind === "point" &&
        t.tilt !== undefined &&
        was?.kind === "point" &&
        was.tilt !== undefined &&
        was.prop === t.prop &&
        !same([was.point, was.tilt], [t.point, t.tilt]);
      return [a, moves ? { ...t, from: since } : t];
    }),
  );
}

/**
 * The frames of a plan placed one at a time (`clipFrames`), for a caller that shares the work out: yields how
 * many are placed, and returns them as `playClip` does.
 */
export function* placeClip(holds: Holds, plan: ClipPlan): Generator<number, Played, undefined> {
  const placed: Placement[] = [];
  holds.define(plan.places);
  for (const frame of clipFrames(holds, plan)) {
    placed.push(frame);
    yield placed.length;
    holds.define(plan.places); // another file's anchors may have been defined meanwhile
  }
  return {
    times: plan.times,
    rotations: placed.map(({ turn, rotations: bent }, f) => bent ?? turned(plan.rotations[f], turn)),
    rootTranslation: placed.map(({ root }) => root),
    holds: plan.holds,
    reach: plan.reach,
  };
}
