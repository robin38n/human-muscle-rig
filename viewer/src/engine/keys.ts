import * as THREE from "three";
import { type HeldClip, type Plumb, type Reach, clipFrames } from "./clipframes";
import { type Holds, type Placement, placesOf, turned } from "./holds";
import { subtree } from "./limbs";
import type { Hold, HoldSpec, HoldTarget, KeySpec, Meta, MotionFile, PropSpec, TargetSpec, Vec3 } from "./meta";
import type { Rig } from "./rig";
import { FPS, frameOf, ringGrip } from "./rings";

export { FPS };

type Q = [number, number, number, number];

export interface KeyPose {
  rotations: THREE.Quaternion[];
  lift?: number;
}

export interface Frames {
  times: number[];
  rotations: THREE.Quaternion[][];
  lift: number[];
}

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

function bentAbout(axis: THREE.Vector3, [x, y, z, w]: Q): number {
  return 2 * Math.atan2((axis.x * x + axis.y * y + axis.z * z) * (w < 0 ? -1 : 1), Math.abs(w));
}

interface Moment {
  first: number;
  last: number;
  key: number;
  gone: number;
  clock: number;
}

function blended<T>(
  { first, last, key: k, gone, clock }: Moment,
  times: number[],
  key: (k: number) => T,
  between: (a: T, b: T, t: number) => T,
): T {
  if (last === first + 1) return between(key(first), key(last), gone);
  const [from, to] = [times[k], times[k + 1]];
  const before = k > first ? times[k - 1] : 2 * from - to;
  const after = k + 1 < last ? times[k + 2] : 2 * to - from;
  const share = (a: number, b: number) => (clock - a) / (b - a);
  const [here, next] = [key(k), key(k + 1)];
  const came = k > first ? key(k - 1) : here;
  const goes = k + 1 < last ? key(k + 2) : next;
  const middle = between(here, next, share(from, to));
  const one = between(between(came, here, share(before, from)), middle, share(before, to));
  const other = between(middle, between(next, goes, share(to, after)), share(from, after));
  return between(one, other, share(from, to));
}

const { clamp } = THREE.MathUtils;
const upTo = (values: number[], x: number) => values.filter((v) => v <= x).length;

export function sample(
  keys: KeySpec[],
  poses: Record<string, KeyPose>,
  fps = FPS,
  label = "clip",
  hinges: (THREE.Vector3 | null)[] = [],
): Frames {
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
  let times: number[] | undefined;
  const counted = () => (times ??= Array.from({ length: frameOf(at[at.length - 1], fps) + 1 }, (_, f) => f / fps));
  let made: Omit<Frames, "times"> | undefined;
  const sampled = () => (made ??= between(keys, poses, at, stops, counted(), hinges));
  return {
    get times() {
      return counted();
    },
    get rotations() {
      return sampled().rotations;
    },
    get lift() {
      return sampled().lift;
    },
  };
}

function between(
  keys: KeySpec[],
  poses: Record<string, KeyPose>,
  at: number[],
  stops: number[],
  times: number[],
  hinges: (THREE.Vector3 | null)[],
) {
  const stopAt = stops.map((k) => at[k]);
  const local = keys.map((key) => poses[key.pose].rotations.map((q) => [q.x, q.y, q.z, q.w] as Q));
  const lifts = keys.map((key) => poses[key.pose].lift ?? 0);
  const frames: Omit<Frames, "times"> = { rotations: [], lift: [] };
  for (const t of times) {
    const run = clamp(upTo(stopAt, t) - 1, 0, stops.length - 2);
    const [a, b] = [stops[run], stops[run + 1]];
    const s = clamp((t - at[a]) / (at[b] - at[a]), 0, 1);
    const u = THREE.MathUtils.smoothstep(s, 0, 1);
    const clock = at[a] + u * (at[b] - at[a]);
    const k = a + clamp(upTo(at.slice(a, b + 1), clock) - 1, 0, b - a - 1);
    const v = b === a + 1 ? u : (clock - at[k]) / (at[k + 1] - at[k]);
    const now = { first: a, last: b, key: k, gone: u, clock };
    const rotations = local[a].map((_, j) => {
      const axis = hinges[j];
      if (!axis) return new THREE.Quaternion(...blended(now, at, (key) => local[key][j], slerp));
      const turn = blended(now, at, (key) => bentAbout(axis, local[key][j]), THREE.MathUtils.lerp);
      return new THREE.Quaternion().setFromAxisAngle(axis, turn);
    });
    const h = clamp((t - at[k]) / (at[k + 1] - at[k]), 0, 1);
    frames.rotations.push(rotations);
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
};

export function faceOf(normal: Vec3): string {
  const size = normal.map(Math.abs);
  const axis = size.indexOf(Math.max(...size));
  const sign = normal[axis] > 0 ? 1 : -1;
  return Object.keys(FACES).find((face) => FACES[face][0] === axis && FACES[face][1] === sign)!;
}

function targetOf(written: TargetSpec, props: PropSpec[]): HoldTarget {
  if (written.pin) return { kind: "pin" };
  const { at, face, swing, tilt } = written;
  const prop = written.prop!;
  if (prop === "floor") {
    if ([at, face, swing, tilt].some((option) => option !== undefined))
      throw new Error("the floor takes a hold as it is, without `at`, `face`, `swing` or `tilt`");
    return { kind: "plane", prop, point: [0, 0, 0], normal: [0, 1, 0] };
  }
  const p = props.find((candidate) => candidate.id === prop);
  if (!p) throw new Error(`no prop ${prop}`);
  if (p.kind === "band") throw new Error(`${prop} is a band: it holds nothing, and its end is its own \`anchor\``);
  if (p.kind === "ring") {
    if (at !== undefined || face !== undefined)
      throw new Error(`${prop} is a ring: a hold on it takes \`swing\` and \`tilt\``);
    return { kind: "point", prop, point: ringGrip(p, swing, tilt), tilt: tilt ?? 0 };
  }
  if (swing !== undefined || tilt !== undefined)
    throw new Error(`${prop} is a ${p.kind}: \`swing\` and \`tilt\` belong to a ring`);
  const unit = (i: number, sign = 1) => [0, 1, 2].map((k) => (k === i ? sign : 0)) as Vec3;
  const along = (d: Vec3, s: number) => p.at.map((v, k) => v + s * d[k]) as Vec3;
  if (p.kind === "cylinder") {
    if (face !== undefined) throw new Error(`${prop} is a cylinder and has no face '${face}'`);
    const axis = unit("xyz".indexOf(p.axis));
    return at === undefined
      ? { kind: "line", prop, point: p.at, axis }
      : { kind: "point", prop, point: along(axis, at) };
  }
  if (at !== undefined) throw new Error(`${prop} is a box: \`at\` only places a hold along a cylinder`);
  const [i, sign] = FACES[face ?? "top"];
  const normal = unit(i, sign);
  return { kind: "plane", prop, point: along(normal, p.size[i] / 2), normal };
}

export function holdOf(spec: HoldSpec, props: PropSpec[], anchors: Meta["anchors"]): Hold {
  const out: Hold = {};
  for (const [name, written] of Object.entries(spec)) {
    for (const anchor of name in anchors ? [name] : [`${name}_r`, `${name}_l`]) {
      if (!(anchor in anchors)) throw new Error(`no anchor ${name}`);
      if (anchor in out) throw new Error(`${anchor} is held twice`);
      if (written.anchor === undefined) {
        out[anchor] = targetOf(written, props);
        if (!anchors[anchor].joint && out[anchor].kind !== "plane")
          throw new Error(`${anchor} is a region: it can only rest on a plane`);
        continue;
      }
      const on = written.anchor in anchors ? written.anchor : written.anchor + (anchor.match(/_[rl]$/)?.[0] ?? "");
      if (!(on in anchors)) throw new Error(`no anchor ${written.anchor} to hold ${anchor} on`);
      if (on === anchor || !anchors[anchor].joint || !anchors[on].joint)
        throw new Error(`${anchor}: a hold on the body holds a point on the point of another anchor`);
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

export function tiesBands(setup: string | undefined, props: PropSpec[], anchors: Meta["anchors"]) {
  for (const band of props)
    if (band.kind === "band" && !anchors[band.anchor]?.joint)
      throw new Error(`setup ${setup}: band ${band.id} ends at a point anchor with its side, not '${band.anchor}'`);
}

export function reachOf(written: string[] | undefined, rig: Pick<Rig, "index">): string[] {
  return (written ?? []).flatMap((name) => (rig.index.has(name) ? [name] : [`${name}_r`, `${name}_l`]));
}

const given = (v: object) => Object.entries(v).filter(([, value]) => value !== undefined);
function same(a: unknown, b: unknown): boolean {
  if (typeof a !== "object" || typeof b !== "object" || !a || !b) return a === b;
  const [one, other] = [given(a), new Map(given(b))];
  return one.length === other.size && one.every(([key, value]) => other.has(key) && same(value, other.get(key)));
}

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

export function solvePose(rig: Rig, motion: MotionFile, name: string): KeyPose {
  const spec = motion.poses?.[name];
  if (!spec) throw new Error(`no pose ${name}`);
  if (spec.base || spec.chains) throw new Error(`pose ${name}: needs \`base\` and \`chains\` resolved first`);
  return { rotations: rig.solve(spec.angles ?? {}), lift: spec.lift ?? 0 };
}

export interface Played {
  times: number[];
  rotations: THREE.Quaternion[][];
  rootTranslation: Vec3[];
  holds: { time: number; hold: Hold }[];
  reach: { time: number; reach: string[] }[];
}

export function playClip(rig: Rig, holds: Holds, meta: Meta, motion: MotionFile, name: string): Played {
  return placeAll(holds, planClip(rig, holds, meta, motion, name));
}

export function placeAll(holds: Holds, plan: ClipPlan): Played {
  const steps = placeClip(holds, plan);
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

export interface ClipPlan extends HeldClip {
  times: number[];
  places: ReturnType<typeof placesOf>;
  reach: Reach;
  fps: number;
  keys: number[];
  plumb: Plumb;
  props: PropSpec[];
}

export function planClip(rig: Rig, holds: Holds, meta: Meta, motion: MotionFile, name: string): ClipPlan {
  const clip = motion.clips?.[name];
  if (!clip) throw new Error(`no clip ${name}`);
  const label = `clip ${name}`;
  if (clip.setup && !motion.setups?.[clip.setup]) throw new Error(`${label}: no setup '${clip.setup}'`);
  const names = [...new Set(clip.keys.map((key) => key.pose))];
  const poses = Object.fromEntries(
    names.filter((pose) => motion.poses?.[pose]).map((pose) => [pose, solvePose(rig, motion, pose)]),
  );
  const frames = sample(clip.keys, poses, FPS, label, rig.hinges);
  const props = clip.setup ? motion.setups![clip.setup].props : [];
  const places = placesOf(rig, meta, motion.anchors);
  holds.define(places);
  const anchors = { ...meta.anchors, ...places };
  tiesBands(clip.setup, props, anchors);
  const timeline: { time: number; hold: Hold }[] = [];
  const reach: { time: number; reach: string[] }[] = [];
  let now: string[] = [];
  let atKey: Hold | undefined;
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
      if (!key.hold && before) {
        const kept = ([a, t]: [string, HoldTarget]): [string, HoldTarget] => [
          a,
          t.kind !== "body" && before[a]?.kind === "pin" ? before[a] : t,
        ];
        hold = Object.fromEntries(Object.entries(hold).map(kept));
      }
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
  return {
    get times() {
      return frames.times;
    },
    get rotations() {
      return frames.rotations;
    },
    get lift() {
      return frames.lift;
    },
    ...{ holds: timeline, reach: legs, places, fps: FPS, keys, plumb, props },
  };
}

const holding = (hold?: Hold) => !!hold && Object.values(hold).some((t) => t.kind !== "body");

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

const settled = (hold: Hold): Hold =>
  Object.fromEntries(
    Object.entries(hold).map(([a, t]) => {
      if (t.kind !== "point" || t.from === undefined) return [a, t];
      const { from: _, ...rest } = t;
      return [a, rest];
    }),
  );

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

export function* placeClip(holds: Holds, plan: ClipPlan): Generator<number, Played, undefined> {
  const placed: Placement[] = [];
  const reclaimOwnPlaces = () => holds.define(plan.places);
  reclaimOwnPlaces();
  for (const frame of clipFrames(holds, plan)) {
    placed.push(frame);
    yield placed.length;
    reclaimOwnPlaces();
  }
  return {
    times: plan.times,
    rotations: placed.map(({ turn, rotations: bent }, f) => bent ?? turned(plan.rotations[f], turn)),
    rootTranslation: placed.map(({ root }) => root),
    holds: plan.holds,
    reach: plan.reach,
  };
}
