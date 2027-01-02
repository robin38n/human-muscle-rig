import * as THREE from "three";
import { EYE, type M3, ZERO, add, apply, mul, pinvSym, sub } from "./algebra";
import {
  type Anchor,
  type Held,
  type Holds,
  type Placement,
  type Target,
  type Targets,
  toTarget,
  turned,
  weighed,
} from "./holds";
import type { Limb } from "./limbs";
import { centreOfMass } from "./mass";
import type { Hold, PropSpec, Vec3 } from "./meta";
import type { Rig } from "./rig";
import { FPS, frameOf, ringTargets } from "./rings";

export type Reach = { time: number; reach: string[] }[];

export type Plumb = { time: number; plumb: boolean }[];

export interface HeldClip {
  rotations: THREE.Quaternion[][];
  holds: { time: number; hold: Hold }[];
  lift: number[];
  fps?: number;
  reach?: Reach;
  keys?: number[];
  plumb?: Plumb;
  props?: PropSpec[];
}

type Fade = { leg: Limb; start: number; end: number; turns: Map<number, THREE.Quaternion> };

const IDENTITY = new THREE.Quaternion();
const GRAVITY = new THREE.Vector3(0, -9.81, 0);

const nextKey = (keys: number[], f: number, fps: number) => keys.find((t) => frameOf(t, fps) > f) ?? f / fps;

function keep(f: number, start: number, end: number, fps: number): number {
  const span = end - start / fps;
  const s = span > 0 ? Math.min(1, (f - start) / fps / span) : Number(f > start);
  return 1 - THREE.MathUtils.smoothstep(s, 0, 1);
}

function eased(before: Held[], now: Held[], made: Set<Anchor>): boolean {
  const same = (a: Target, b: Target) =>
    a === b ||
    (a.kind === b.kind &&
      a.point.equals(b.point) &&
      (a.direction && b.direction ? a.direction.equals(b.direction) : a.direction === b.direction));
  const was = (anchor: Anchor) => before.find((h) => h.anchor === anchor);
  const taken = now.filter(({ anchor }) => !was(anchor));
  const changed = taken.length > 0 || before.length > now.length - taken.length;
  return (
    before.length > 0 &&
    changed &&
    taken.every(({ anchor }) => made.has(anchor)) &&
    now.every(({ anchor, target }) => !was(anchor) || same(was(anchor)!.target, target))
  );
}

function fixedBy(held: Held[], soft: Set<string>): M3 {
  const weights = weighed(held, soft);
  const A = held.reduce(
    (s, { target }, k) =>
      add(
        s,
        target.fixes.map((v) => weights[k] * weights[k] * v),
      ),
    ZERO,
  );
  return mul(pinvSym(A), A);
}

export function* clipFrames(holds: Holds, clip: HeldClip): Generator<Placement, void, undefined> {
  const { rotations: frames, fps = FPS, plumb = [] } = clip;
  if (!plumb.some((stop) => stop.plumb)) {
    yield* heldFrames(holds, clip);
    return;
  }
  const at = plumb.map(({ time }) => frameOf(time, fps));
  const placedBy: [Held[], Limb[]][] = [];
  const placed: Placement[] = [];
  const angles: number[] = [];
  const plumbed = (f: number, angle?: number) => {
    try {
      const [held, legs] = placedBy[f] ?? [[], []];
      return holds.plumbed(frames[f], placed[f], held, legs, angle);
    } catch (problem) {
      throw new Error(`at ${(f / fps).toFixed(2)} s (frame ${f}): ${(problem as Error).message}`);
    }
  };
  let next = 0;
  for (const frame of heldFrames(holds, clip, placedBy)) {
    placed.push(frame);
    while (angles.length < at.length && at[angles.length] < placed.length) {
      angles.push(plumb[angles.length].plumb ? plumbed(at[angles.length]).angle : 0);
    }
    for (; next < placed.length; next++) {
      const k = Math.min(Math.max(at.filter((a) => a <= next).length - 1, 0), at.length - 2);
      if (angles.length < k + 2) break;
      const span = at[k + 1] - at[k];
      const s = span ? Math.min(1, Math.max(0, (next - at[k]) / span)) : 1;
      const u = THREE.MathUtils.smoothstep(s, 0, 1);
      const turns = (u < 1 && plumb[k].plumb) || (u > 0 && plumb[k + 1].plumb);
      yield turns ? plumbed(next, (1 - u) * angles[k] + u * angles[k + 1]).placed : placed[next];
    }
  }
}

function* heldFrames(
  holds: Holds,
  { rotations: frames, holds: timeline, lift, fps = FPS, reach = [], keys = [], props = [] }: HeldClip,
  placedBy?: [Held[], Limb[]][],
): Generator<Placement, void, undefined> {
  if (!timeline.length) {
    for (const [f, q] of frames.entries()) yield holds.placement(q, [], { lift: lift[f] });
    return;
  }
  const times = [...new Set([...timeline, ...reach].map((h) => h.time))].sort((a, b) => a - b);
  const latest = <T extends { time: number }>(list: T[], time: number) => list.filter((h) => h.time <= time).at(-1);
  const begins = new Map<number, { hold: Targets; reach: string[] }[]>();
  for (const time of times) {
    const now = latest(reach, time)?.reach ?? [];
    const at = timeline.filter((h) => h.time === time);
    for (const { hold } of at.length ? at : [latest(timeline, time)!]) {
      const f = frameOf(time, fps);
      begins.set(f, [...(begins.get(f) ?? []), { hold: holds.targets(hold, props), reach: now }]);
    }
  }
  const rig = holds.rig;
  let started = false;
  let fixed: Held[] = [];
  let pins = new Map<Anchor, Target>();
  let near: Vec3 = [0, 0, 0];
  let turn = new THREE.Quaternion();
  let legs: Limb[] = [];
  let soft = new Set<string>();
  const straight = new Set<number>();
  let fading: Fade[] = [];
  let shifts: { start: number; end: number; shift: THREE.Vector3 }[] = [];
  let takeoff: { frame: number; turn: THREE.Quaternion; out: Placement } | null = null;
  let air: THREE.Quaternion[][] = [];
  for (const [f, q] of frames.entries()) {
    let out: Placement;
    try {
      if (takeoff && !begins.has(f)) {
        air.push(
          fade(
            rig,
            q.map((r) => r.clone()),
            f,
            fps,
            fading,
          ),
        );
        continue;
      }
      if (takeoff) [near, turn, pins, started] = [takeoff.out.root, takeoff.turn, new Map(), false];
      const reached = new Map(legs.map((leg) => [leg.joints[0], leg]));
      const [start, startSoft, made] = [fixed, soft, new Set<Anchor>()];
      let now: string[] | null = null;
      let flies = false;
      for (const begin of begins.get(f) ?? []) {
        const { hold } = begin;
        if (!hold.length) {
          flies = true;
          continue;
        }
        now = begin.reach;
        const first = !started;
        started = true;
        const before = first ? hold.filter((h): h is Held => h.target !== "pin") : fixed;
        if (first) soft = holds.limbs.heldBy(begin.reach, hold);
        let { turn: was, root } = holds.placement(q, before, { lift: lift[f], near, turn, soft });
        let posed = turned(q, was);
        if (first) legs = holds.limbs.legs(begin.reach, before, rig.world(posed, root), hold);
        if (legs.length) {
          const bent = holds.settled(q, was, root, before, legs);
          ({ turn: was, root, rotations: posed } = bent);
          for (const arm of bent.straight) straight.add(arm);
        }
        if (first && takeoff) {
          const took = takeoff.out;
          const from = rig.world(took.rotations ?? turned(frames[takeoff.frame], took.turn), took.root);
          const off = centreOfMass(holds.segments, from);
          off.sub(centreOfMass(holds.segments, rig.world(posed, root)));
          const free = apply(sub(EYE, fixedBy(before, soft)), off);
          root = [root[0] + free.x, root[1] + free.y, root[2] + free.z];
        }
        let world = rig.world(posed, root);
        const own = holds.limbs.heldBy(begin.reach, hold);
        if (!first) {
          const taken = hold.filter(
            (h): h is Held =>
              h.target !== "pin" && own.has(h.anchor.name) && !before.some(({ anchor }) => anchor === h.anchor),
          );
          const coming = holds.limbs
            .legs(begin.reach, [...before, ...taken], world, hold)
            .filter((leg) => leg.held.some(({ anchor }) => taken.some((h) => h.anchor === anchor)));
          if (coming.length) {
            const bend = (legs: Limb[]) => holds.limbs.bend(posed, root, legs);
            const bent = holds.reaching(posed, root, coming, bend, [...before, ...taken]);
            for (const [{ aligned, joints }] of bent.missed) if (aligned) straight.add(joints[0]);
            posed = bent.rotations;
            world = rig.world(posed, root);
          }
        }
        const pinned = (h: Targets[number]) =>
          h.target === "pin" || (own.has(h.anchor.name) && h.target.kind !== "point");
        for (const { anchor } of hold.filter(pinned)) if (!pins.has(anchor)) made.add(anchor);
        pins = new Map(
          hold
            .filter(pinned)
            .map(({ anchor }) => [anchor, pins.get(anchor) ?? toTarget("point", holds.at(anchor, world))]),
        );
        fixed = hold.map(({ anchor, target }) => ({ anchor, target: pins.get(anchor) ?? (target as Target) }));
        legs = holds.limbs
          .legs(begin.reach, fixed, world, hold)
          .map((leg) => (straight.has(leg.joints[0]) ? { ...leg, aligned: true } : leg));
        soft = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
        for (const leg of legs) reached.set(leg.joints[0], leg);
      }
      const moved = props.length ? holds.targets(ringTargets(timeline, props, f, fps)) : [];
      if (moved.length) {
        const at = ({ anchor, target }: Held): Held => ({
          anchor,
          target: (moved.find((m) => m.anchor === anchor)?.target as Target | undefined) ?? target,
        });
        fixed = fixed.map(at);
        legs = legs.map((leg) => ({ ...leg, held: leg.held.map(at) }));
      }
      const reaching = new Set(legs.map((leg) => leg.joints[0]));
      const gone = [...reached.values()].filter((leg) => now !== null && !reaching.has(leg.joints[0]));
      const placed: Placement = holds.placement(q, fixed, { lift: lift[f], near, turn, soft });
      if (!flies && !takeoff && eased(start, fixed, made)) {
        const kept = holds.placement(q, start, { lift: lift[f], near, turn, soft: startSoft });
        const shift = new THREE.Vector3(...kept.root).sub(new THREE.Vector3(...placed.root));
        shifts.push({ start: f, end: nextKey(keys, f, fps), shift: apply(fixedBy(fixed, soft), shift) });
      }
      const root = new THREE.Vector3(...placed.root);
      for (const { start, end, shift } of shifts) root.addScaledVector(shift, keep(f, start, end, fps));
      placed.root = root.toArray() as Vec3;
      shifts = shifts.filter(({ end }) => f / fps < end);
      if (legs.length || gone.length) {
        Object.assign(placed, holds.settled(q, placed.turn, placed.root, fixed, [...legs, ...gone]));
      }
      [near, turn] = [placed.root, placed.turn];
      if (placedBy) placedBy[f] = [fixed, legs];
      const ending = [...gone, ...(flies ? legs : [])];
      const firsts = new Set([...reaching, ...ending.map((leg) => leg.joints[0])]);
      fading = fading.filter(({ leg }) => !firsts.has(leg.joints[0]));
      for (const leg of ending) {
        const end = nextKey(keys, f, fps);
        const turns = new Map(leg.joints.map((j) => [j, placed.rotations![j].clone().multiply(q[j].clone().invert())]));
        fading.push({ leg, start: f, end, turns });
      }
      const rotations = fading.some(({ start }) => start < f)
        ? fade(rig, placed.rotations ?? turned(q, placed.turn).map((r) => r.clone()), f, fps, fading)
        : (fade(rig, [], f, fps, fading), placed.rotations);
      out = { turn: placed.turn, root: placed.root, ...(rotations && { rotations }) };
      if (takeoff) {
        yield* flight(holds, frames, air, takeoff, f, out, fps);
        [takeoff, air] = [null, []];
      }
      if (flies) [takeoff, legs, soft, shifts] = [{ frame: f, turn: placed.turn, out }, [], new Set(), []];
    } catch (problem) {
      throw new Error(`at ${(f / fps).toFixed(2)} s (frame ${f}): ${(problem as Error).message}`);
    }
    yield out;
  }
}

function fade(rig: Rig, rotations: THREE.Quaternion[], f: number, fps: number, fading: Fade[]): THREE.Quaternion[] {
  for (const { start, end, turns } of fading) {
    if (start >= f) continue;
    const share = keep(f, start, end, fps);
    for (const [j, d] of turns) {
      rotations[j] = new THREE.Quaternion().slerpQuaternions(IDENTITY, d, share).multiply(rotations[j]);
    }
    rig.settled(rotations, [...turns.keys()]);
  }
  fading.splice(0, fading.length, ...fading.filter(({ end }) => f / fps < end));
  return rotations;
}

function* flight(
  holds: Holds,
  frames: THREE.Quaternion[][],
  air: THREE.Quaternion[][],
  takeoff: { frame: number; turn: THREE.Quaternion; out: Placement },
  landing: number,
  out: Placement,
  fps: number,
): Generator<Placement, void, undefined> {
  if (!holds.segments.length) throw new Error("a clip that flies needs the metadata's masses");
  const rig = holds.rig;
  const start = takeoff.frame;
  const posed = (f: number, p: Placement) => p.rotations ?? turned(frames[f], p.turn);
  const a = centreOfMass(holds.segments, rig.world(posed(start, takeoff.out), takeoff.out.root));
  const b = centreOfMass(holds.segments, rig.world(posed(landing, out), out.root));
  const span = (landing - start) / fps;
  for (const [k, own] of air.entries()) {
    const t = (k + 1) / fps;
    const turn = new THREE.Quaternion().slerpQuaternions(takeoff.turn, out.turn, t / span);
    const rotations = turned(own, turn);
    const centre = a
      .clone()
      .addScaledVector(b.clone().sub(a), t / span)
      .addScaledVector(GRAVITY, 0.5 * t * (t - span));
    const root = centre.sub(centreOfMass(holds.segments, rig.world(rotations, [0, 0, 0])));
    yield { turn, root: root.toArray() as Vec3, rotations };
  }
}
