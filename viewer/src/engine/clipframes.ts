// The frames of a clip placed one after the other by its holds: what carries over from frame to frame (pins, limbs let
// go, flights) and `plumb` (`roots` in pipeline/anchors.py). `Holds` (holds.ts) places each.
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
import { type Leg, trouble } from "./limbs";
import { centreOfMass } from "./mass";
import type { Hold, PropSpec, Vec3 } from "./meta";
import type { Rig } from "./rig";
import { ringTargets } from "./rings";

/** A clip's legs and arms that reach, by their thigh and upper arm joints, each from `time` (seconds) until the next. */
export type Reach = { time: number; reach: string[] }[];

/** A clip's keys that stop, each by its time (seconds) with whether gravity places it (`plumb`). */
export type Plumb = { time: number; plumb: boolean }[];

/** A clip's frames as sampled, with what keeps them in place (`clipFrames`). */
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

/** A limb let go in frame `start`: until `end` (the next key's time) it keeps a share of the turn on its joints. */
type Fade = { leg: Leg; start: number; end: number; turns: Map<number, THREE.Quaternion> };

const IDENTITY = new THREE.Quaternion();
const GRAVITY = new THREE.Vector3(0, -9.81, 0); // metres per second squared: what carries a body that nothing holds

/** The time of the first key after frame `f`, or of the frame itself where none follows. */
const nextKey = (keys: number[], f: number, fps: number) => keys.find((t) => Math.round(t * fps) > f) ?? f / fps;

/** What frame `f` keeps of something let go in frame `start`: 1 - u, the keys' ease u of the share of time to `end`. */
function keep(f: number, start: number, end: number, fps: number): number {
  const span = end - start / fps;
  const s = span > 0 ? Math.min(1, (f - start) / fps / span) : Number(f > start);
  return 1 - s * s * (3 - 2 * s);
}

/**
 * Whether the targets `now` of a frame differ from `before` only by anchors let go and by anchors taken again on pins
 * this frame set where they came down (`made`): every anchor held in both is held the same.
 */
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

/** Projector onto the directions of the root's translation that `held` fixes, weighed as `placement` weighs them. */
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

/**
 * Every frame of a clip (`HeldClip`), placed by its holds (as a clip in the metadata has them, in order of time), each
 * from the frame nearest its time until the next begins; holds that begin in the same frame begin there in turn. A
 * pin keeps its anchor where it was in that first frame: where the hold before had put it or, in the first hold,
 * where the other targets put it. In directions the holds leave free, each frame keeps the turn and translation of
 * the frame before. The legs and arms of `reach` are bent to their held feet and hands in every frame, a sole held
 * on points keeping its turn of the hold's first frame, a hand what `Limbs.legs` says; heel and ball of a leg and the
 * anchor of an arm, held on a plane or a line, are pinned on it where they are in that frame, so that they do not
 * slide and the root follows them. Without holds every frame rests on the floor by itself, `lift[f]` metres above
 * it. Throws, naming the frame, where a limb cannot reach.
 *
 * `keys`: the times of the clip's keys. A limb whose hand or foot a hold lets go of, or whose reach a key ends,
 * reaches in that frame as in the hold before; after it, it keeps the turn it had there on top of the frame's own, let
 * go by the ease of the keys up to the next key. A hand or foot that a later hold takes again, of a limb that reaches,
 * is bent onto its target in that frame and pinned there. A hold that holds nothing lets go of everything: its frame
 * is the last on the ground, placed by the hold before, and the next hold begins as the first of a clip, from where
 * the figure took off, moved in the directions its targets leave free so that the centre of mass lies where it was at
 * the takeoff; in the frames between, the centre of mass (the metadata's `masses`) flies from where it took off to
 * where it lands in the time between under gravity alone, and the turn on the root goes from the one to the other at
 * a steady rate (`roots` in pipeline/anchors.py).
 *
 * `props`: of the clip's setup, where rings move between keys: a hand on one is held where the ring is in each frame
 * (engine/rings.ts `ringTargets`).
 *
 * A frame at a time, for a caller that shares the work out (the viewer, between the page's frames).
 *
 * `plumb`: the keys that stop, each with whether gravity places it, where some are (`_plumbed` in the pipeline): the
 * frame of such a key turns as a whole about the axis its holds leave free until its centre of mass lies in the
 * upright plane through it, the frame of a key that stops without it by none, and the frames between two keys by
 * (1 - u) times the one's angle and u times the other's, u = s² (3 - 2s), s the share of the frames from the one to
 * the other. A frame comes once the key that ends its run is placed. Throws, naming the frame, where a frame that
 * turns has no such axis.
 */
export function* clipFrames(holds: Holds, clip: HeldClip): Generator<Placement, void, undefined> {
  const { rotations: frames, holds: timeline, fps = 30, plumb = [] } = clip;
  if (!plumb.some((stop) => stop.plumb)) {
    yield* heldFrames(holds, clip);
    return;
  }
  if (!timeline.length) throw new Error("plumb needs a hold: it turns the figure about the axis its holds leave free");
  const at = plumb.map(({ time }) => Math.round(time * fps));
  const placedBy: [Held[], Leg[]][] = [];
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
  let next = 0; // the next frame to come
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
      const u = s * s * (3 - 2 * s);
      const turns = (u < 1 && plumb[k].plumb) || (u > 0 && plumb[k + 1].plumb);
      yield turns ? plumbed(next, (1 - u) * angles[k] + u * angles[k + 1]).placed : placed[next];
    }
  }
}

// The frames of `clip` placed by its holds and limbs, before `plumb` turns any; `placedBy` takes, by frame, the
// targets that place it and the limbs that reach them (none in the air).
function* heldFrames(
  holds: Holds,
  { rotations: frames, holds: timeline, lift, fps = 30, reach = [], keys = [], props = [] }: HeldClip,
  placedBy?: [Held[], Leg[]][],
): Generator<Placement, void, undefined> {
  if (!timeline.length) {
    for (const [f, q] of frames.entries()) yield holds.placement(q, [], { lift: lift[f] });
    return;
  }
  const times = [...new Set([...timeline, ...reach].map((h) => h.time))].sort((a, b) => a - b);
  const latest = <T extends { time: number }>(list: T[], time: number) => list.filter((h) => h.time <= time).at(-1);
  // holds that begin in the same frame begin there in turn
  const begins = new Map<number, { hold: Targets; reach: string[] }[]>();
  for (const time of times) {
    const now = latest(reach, time)?.reach ?? [];
    const at = timeline.filter((h) => h.time === time);
    for (const { hold } of at.length ? at : [latest(timeline, time)!]) {
      const f = Math.round(time * fps);
      begins.set(f, [...(begins.get(f) ?? []), { hold: holds.targets(hold), reach: now }]);
    }
  }
  const rig = holds.rig;
  let started = false;
  let fixed: Held[] = [];
  let pins = new Map<Anchor, Target>();
  let near: Vec3 = [0, 0, 0];
  let turn = new THREE.Quaternion();
  let legs: Leg[] = [];
  let soft = new Set<string>();
  let fading: Fade[] = [];
  let shifts: { start: number; end: number; shift: THREE.Vector3 }[] = [];
  let takeoff: { frame: number; turn: THREE.Quaternion; out: Placement } | null = null;
  let air: THREE.Quaternion[][] = []; // the rotations of the frames in the air, placed once the landing is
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
      // the landing begins as a clip's first hold, where the figure took off
      if (takeoff) [near, turn, pins, started] = [takeoff.out.root, takeoff.turn, new Map(), false];
      const reached = new Map(legs.map((leg) => [leg.joints[0], leg])); // the limbs that reach in this frame
      const [start, startSoft, made] = [fixed, soft, new Set<Anchor>()]; // made: the pins this frame sets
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
        // the first hold: feet and hands come down as the limbs that reach put them on its targets
        if (first) legs = holds.limbs.legs(begin.reach, before, rig.world(posed, root), hold);
        // the limbs reach as in the hold before, so that feet and hands are where the pins take them
        if (legs.length) ({ turn: was, root, rotations: posed } = holds.settled(q, was, root, before, legs));
        if (first && takeoff) {
          // the centre of mass lands above where it took off, in the directions the landing's targets leave free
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
          // a hand or foot taken again by a limb that reaches comes down on its target
          const taken = hold.filter(
            (h): h is Held =>
              h.target !== "pin" && own.has(h.anchor.name) && !before.some(({ anchor }) => anchor === h.anchor),
          );
          const coming = holds.limbs
            .legs(begin.reach, [...before, ...taken], world, hold)
            .filter((leg) => leg.held.some(({ anchor }) => taken.some((h) => h.anchor === anchor)));
          if (coming.length) {
            const bent = holds.limbs.bend(posed, root, coming);
            const problem = trouble(rig, bent.missed);
            if (problem) throw new Error(problem);
            posed = bent.rotations;
            world = rig.world(posed, root);
          }
        }
        // heel and ball of a leg and the anchor of an arm that reaches are pinned where they are, on a plane or a
        // line too: they do not slide
        const pinned = (h: Targets[number]) =>
          h.target === "pin" || (own.has(h.anchor.name) && h.target.kind !== "point");
        for (const { anchor } of hold.filter(pinned)) if (!pins.has(anchor)) made.add(anchor);
        pins = new Map(
          hold
            .filter(pinned)
            .map(({ anchor }) => [anchor, pins.get(anchor) ?? toTarget("point", holds.at(anchor, world))]),
        );
        fixed = hold.map(({ anchor, target }) => ({ anchor, target: pins.get(anchor) ?? (target as Target) }));
        legs = holds.limbs.legs(begin.reach, fixed, world, hold);
        soft = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
        for (const leg of legs) reached.set(leg.joints[0], leg);
      }
      // the hands on rings that move between keys, where the rings are now
      const moved = props.length ? holds.targets(ringTargets(timeline, props, f, fps)) : [];
      if (moved.length) {
        const at = ({ anchor, target }: Held): Held => ({
          anchor,
          target: (moved.find((m) => m.anchor === anchor)?.target as Target | undefined) ?? target,
        });
        fixed = fixed.map(at);
        legs = legs.map((leg) => ({ ...leg, held: leg.held.map(at) }) as Leg);
      }
      // limbs whose hands or feet are let go, or whose reach a key ends, reach as in the hold before, in this frame
      const reaching = new Set(legs.map((leg) => leg.joints[0]));
      const gone = [...reached.values()].filter((leg) => now !== null && !reaching.has(leg.joints[0]));
      const placed: Placement = holds.placement(q, fixed, { lift: lift[f], near, turn, soft });
      // where the hold before had put the root, eased out by the next key where anchors are let go or taken on pins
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

// `rotations` (frame `f`, changed) with each limb of `fading` let go before it turned on top of its own rotations by
// its turn, eased out as the keys ease; the in-between joints take their shares. Fades that have ended are dropped.
function fade(rig: Rig, rotations: THREE.Quaternion[], f: number, fps: number, fading: Fade[]): THREE.Quaternion[] {
  for (const { start, end, turns } of fading) {
    if (start >= f) continue;
    const share = keep(f, start, end, fps);
    for (const [j, d] of turns) {
      rotations[j] = new THREE.Quaternion().slerpQuaternions(IDENTITY, d, share).multiply(rotations[j]);
      for (const joint of rig.joints) {
        if (joint.ease?.of === j) rotations[joint.index].slerpQuaternions(IDENTITY, rotations[j], joint.ease.share);
      }
    }
  }
  fading.splice(0, fading.length, ...fading.filter(({ end }) => f / fps < end));
  return rotations;
}

// The frames in the air between the takeoff and the landing frame (`landing`, placed as `out`): the centre of mass
// on the throw from where it was at the takeoff to where it is at the landing in the time between under gravity
// alone, and the turn on the root going from the one to the other at a steady rate.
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
