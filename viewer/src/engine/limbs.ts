// The legs and arms that reach: what a hold makes them hold, and the solve that bends them to it (`reach` in
// pipeline/limbs.py). `Holds` (holds.ts) places the figure and calls these.
import * as THREE from "three";
import { type Decomposition, apply, boundedStep } from "./algebra";
import type { Anchor, Held, Target, Targets } from "./holds";
import type { Meta, Vec3 } from "./meta";
import type { Rig } from "./rig";

type World = ReturnType<Rig["world"]>;

/** A leg or an arm that bends to its held foot or hand, and how its last joint, the foot or the hand, turns. */
export interface Limb {
  joints: number[]; // from the thigh or upper arm down to the joint its held places move with
  held: Held[]; // the heel and the ball of a leg, the one anchor of an arm
  keep: [THREE.Vector3, THREE.Vector3][]; // (direction in the last joint's frame, the world direction it keeps)
  level: [THREE.Vector3, THREE.Vector3][]; // (direction in the last joint's frame, the normal it stays square to)
  girdle: number[]; // joints whose turn the first joint's own rotation takes back (the shoulder rhythm's)
  knee: number | null; // a leg's shin
}

export const REACH_STEPS = 30; // steps of a limb's solve at most
const REACH_STILL = 1e-10; // radians: a smaller step ends it
const REACH_LONGEST = 0.2; // radians: a step that turns an angle further is shortened to this
const REACH_SLACK = 1e-3; // a step that leaves the targets further off than this and than before is halved
const REACH_HALVINGS = 12; // halvings of a step at most: a share of 1/4096 that comes no closer ends the solve
export const REACH_MISS = 0.005; // metres: a limb whose held anchor ends further off its target cannot reach it
export const REACH_TURN = 3; // degrees: nor one whose sole or hand ends further off the turn it keeps
const KNEE_LOCK = 90; // degrees of knee flexion from which the shin turns its full range; straight it does not turn

export type Off = { metres: number; anchor: string; degrees: number };
export type Rows = { residual: number[]; jacobian: number[][] };
export type Turn = { axis: THREE.Vector3; origin: THREE.Vector3 };

const IDENTITY = new THREE.Quaternion();
const rad = THREE.MathUtils.degToRad;
const deg = THREE.MathUtils.radToDeg;
const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

export class Limbs {
  /** The upper arm, by which `reach` names an arm (with its side): the joint the shoulder rhythm drives. */
  readonly arm: string | null;
  readonly #rig: Rig;
  readonly #girdle: string[]; // the joints the rhythm turns with it
  readonly #at: (anchor: Anchor, world: World, on?: Target) => THREE.Vector3;

  /** `at`: where an anchor is for joint world transforms, on a target (`Holds.at`). */
  constructor(meta: Meta, rig: Rig, at: (anchor: Anchor, world: World, on?: Target) => THREE.Vector3) {
    this.#rig = rig;
    this.#at = at;
    const rule = meta.drivers?.shoulder_rhythm;
    this.arm = rule?.arm ?? null;
    this.#girdle = Object.keys(rule?.split ?? {}).map((target) => target.split(".")[0]);
  }

  isArm(joint: string): boolean {
    return this.arm !== null && joint === this.arm + joint.slice(-2);
  }

  /** Those of `anchors` that hold the limb of `joint`: an arm's are on a joint of its hand, a leg's its heel and ball. */
  holding(joint: string, anchors: Anchor[]): Anchor[] {
    const side = joint.slice(-2);
    if (!this.isArm(joint)) return anchors.filter((a) => a.name === `heel${side}` || a.name === `ball${side}`);
    const below = subtree(this.#rig, this.#rig.index.get(joint)!);
    return anchors.filter((a) => a.joint !== null && below.has(a.joint));
  }

  /** Whether `anchors` are what the limb of `joint` needs to bend to them: a leg both its anchors, an arm one. */
  canReach(joint: string, anchors: Anchor[]): boolean {
    return this.holding(joint, anchors).length === (this.isArm(joint) ? 1 : 2);
  }

  /** Names of the anchors of `hold` that the limbs of `reach` hold. */
  heldBy(reach: string[], hold: Targets): Set<string> {
    const anchors = hold.map((h) => h.anchor);
    return new Set(reach.flatMap((joint) => this.holding(joint, anchors)).map((a) => a.name));
  }

  /**
   * The legs and arms of `reach` (thigh and upper arm joints) for the targets `fixed`, `world` placing the joints as they
   * are where the hold begins. A leg whose heel or ball holds nothing (a pin in a pose shown by itself), or an arm whose
   * hand holds nothing, is left out. `written`: the hold as written, where `fixed` pins what it holds on a plane or a line
   * (in a clip). An arm's hand keeps, of its turn in `world`: on a line, its angle to the line, free to roll about it;
   * on a plane it is not pinned to, its tilt to the plane, free to turn about its normal; else all of it.
   */
  legs(reach: string[], fixed: Held[], world: World, written: Targets = fixed): Limb[] {
    const rig = this.#rig;
    return reach.flatMap((name): Limb[] => {
      const side = name.slice(-2);
      if (this.isArm(name)) {
        const hand = this.#hand(name, fixed, world, written);
        return hand ? [hand] : [];
      }
      const heel = fixed.find((h) => h.anchor.name === `heel${side}`);
      const ball = fixed.find((h) => h.anchor.name === `ball${side}`);
      if (!heel || !ball) return [];
      const child = (j: number) => rig.joints.findIndex((k) => k.parent === j && !k.ease);
      const thigh = rig.index.get(name)!;
      const joints = [thigh, child(thigh), child(child(thigh))];
      const at = ({ anchor }: Held) => anchor.offset.clone().add(rig.joints[anchor.joint!].position);
      const along = at(ball).sub(at(heel)).setY(0);
      const across = new THREE.Vector3(0, 1, 0).cross(along).normalize(); // across the sole at rest
      // a sole held on a plane stays lying in it; one held on points keeps the direction it has
      const plane = [heel, ball].find(({ target }) => target.kind === "plane")?.target.direction;
      const level: Limb["level"] = plane ? [[across, plane]] : [];
      const keep: Limb["keep"] = plane ? [] : [[across, across.clone().applyQuaternion(world.rotation[joints[2]])]];
      return [{ joints, held: [heel, ball], keep, level, girdle: [], knee: joints[1] }];
    });
  }

  // An arm limb for the upper arm `name` whose hand holds one of `fixed`, else null.
  #hand(name: string, fixed: Held[], world: World, written: Targets): Limb | null {
    const rig = this.#rig;
    const limb = rig.index.get(name)!;
    const own = this.holding(
      name,
      fixed.map((h) => h.anchor),
    );
    const held = fixed.filter(({ anchor }) => own.includes(anchor));
    if (held.length !== 1) return null;
    const [{ anchor, target }] = held;
    const joints = [anchor.joint!];
    while (joints.at(-1) !== limb) joints.push(rig.joints[joints.at(-1)!].parent);
    joints.reverse();
    const turn = world.rotation[anchor.joint!];
    const back = turn.clone().invert();
    const source = written.find((h) => h.anchor === anchor)?.target ?? target;
    const kind = source === "pin" ? "pin" : source.kind;
    const along = (direction: THREE.Vector3): [THREE.Vector3, THREE.Vector3][] => [
      [direction.clone().applyQuaternion(back), direction.clone()],
    ];
    const keep =
      kind === "line"
        ? along((source as Target).direction!)
        : source !== "pin" && source.tilt !== undefined // on a ring, which turns with the hand: none
          ? []
          : kind === "plane" && target.kind === "plane"
            ? along(target.direction!)
            : [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0)].map((v): [THREE.Vector3, THREE.Vector3] => [
                v,
                v.clone().applyQuaternion(turn),
              ]);
    const side = name.slice(-2);
    const girdle = this.#girdle.map((g) => rig.index.get(g + side)!).sort((a, b) => a - b);
    return { joints, held: [{ anchor, target }], keep, level: [], girdle, knee: null };
  }

  /**
   * Local rotations with every limb of `legs` bent to its held places; the root stays where it is. A leg: thigh, shin and
   * foot take the angles nearest to those `Rig.decompose` reads from the rotations they have (all rotations alike, in
   * radians) at which heel and ball are on their targets and the sole lies flat: its across direction square to the
   * normal of the plane the heel or ball is held on, or as `keep`. Each angle stays within its limit, the shin's rotation
   * within that share of it that the knee's flexion is of KNEE_LOCK, and the knee does not straighten past 0 or the
   * given flexion if that is less. An arm: upper arm, forearm, its twist and hand take the angles nearest to the
   * given ones (the upper arm's read together with the shoulder blade's turn, which stays) at which the hand's anchor
   * is on its target and the hand keeps the directions of `keep`, each within its limit. Each step meets the targets
   * to first order by least squares and goes the rest of the way towards the given angles; an angle it would take
   * past a bound stays at the bound and the others step again. Where that step turns an angle by more than
   * REACH_LONGEST, or leaves the targets further off than before (and than REACH_SLACK), the step towards half the
   * targets and half the way is taken instead, and so on (`reach` in pipeline/limbs.py). Returns too how far each limb
   * ends off and at which angles; it does not throw: `Holds.pose` and `clipFrames` do where a limb cannot reach.
   */
  bend(q: THREE.Quaternion[], root: Vec3, legs: Limb[]) {
    let rotations = q.map((r) => r.clone());
    const missed: [Limb, Off][] = [];
    const angles: number[][] = [];
    for (const leg of legs) {
      const limb = this.limb(rotations, leg);
      const base = rotations;
      const rows = (theta: number[]) => limb.rows(this.#rig.world(limb.posed(base, theta), root), theta);
      const toward = (theta: number[]) => limb.authored.map((a, k) => rad(a - theta[k]));
      const [lo, hi] = limb.bounds(limb.authored);
      const start = limb.authored.map((a, k) => THREE.MathUtils.clamp(a, lo[k], hi[k]));
      const { theta, residual } = steps(rows, start, toward, limb.bounds);
      rotations = limb.eased(limb.posed(base, theta));
      missed.push([leg, offOf(leg, residual)]);
      angles.push(theta);
    }
    return { rotations, missed, angles };
  }

  /** A limb of `reach` set up on the local rotations `q` of a frame: its angles, their bounds and the frame's own. */
  limb(q: THREE.Quaternion[], leg: Limb) {
    const rig = this.#rig;
    const first = leg.joints[0];
    const carried = leg.girdle.reduce((c, g) => c.multiply(q[g]), new THREE.Quaternion()); // the girdle's rotation
    const names = leg.joints.flatMap((j) => rig.joints[j].dof.map(([name]) => [j, name] as [number, string]));
    // an arm's own rotation with its blade's turn, as the pose writes it
    const given = new Map(
      leg.joints.map((j) => [j, rig.decompose(j, j === first ? carried.clone().multiply(q[j]) : q[j])]),
    );
    const authored = names.map(([j, name]) => given.get(j)![name] ?? 0);
    const [low, high] = [0, 1].map((k) => names.map(([j, name]) => rig.limit(j, name)[k]));
    let bounds: (theta: number[]) => number[][] = () => [low, high];
    if (leg.knee !== null) {
      const bend = names.findIndex(([j, name]) => j === leg.knee && name === "flexion");
      const twist = names.findIndex(([j, name]) => j === leg.knee && name === "rotation");
      low[bend] = Math.max(low[bend], Math.min(0, authored[bend])); // the knee bends to the foot, not back past the frame's own
      bounds = (theta: number[]) => {
        const share = Math.min(1, Math.max(0, theta[bend]) / KNEE_LOCK);
        const lo = low.map((v, k) => (k === twist ? v * share : v));
        const hi = high.map((v, k) => (k === twist ? v * share : v));
        return [lo, hi];
      };
    }
    const posed = (base: THREE.Quaternion[], theta: number[]) => {
      const p = base.map((r) => r.clone());
      for (const j of leg.joints) {
        p[j] = rig.compose(j, Object.fromEntries(names.flatMap(([k, name], i) => (k === j ? [[name, theta[i]]] : []))));
      }
      p[first].premultiply(carried.clone().invert());
      return p;
    };
    // in-between joints take their shares
    const eased = (out: THREE.Quaternion[]) => {
      for (const j of rig.joints) {
        if (j.ease && leg.joints.includes(j.ease.of))
          out[j.index].slerpQuaternions(IDENTITY, out[j.ease.of], j.ease.share);
      }
      return out;
    };
    const rows = (world: World, theta: number[], extra: Turn[] = [], own?: Turn[]) =>
      this.#reachRows(world, leg, names, theta, carried, extra, own);
    const size = 3 * leg.held.length + leg.level.length + 3 * leg.keep.length;
    return { names, authored, bounds, posed, eased, rows, size, carried, leg };
  }

  // Residuals of a limb's held places, then of the directions of `level` and of `keep`, and their derivatives by its
  // angles in radians, then by the turns `extra`.
  #reachRows(
    world: World,
    leg: Limb,
    names: [number, string][],
    theta: number[],
    carried: THREE.Quaternion,
    extra: Turn[],
    own = this.turns(world, leg, names, theta, carried),
  ): Rows {
    const turns = [...own, ...extra];
    const residual: number[] = [];
    const jacobian: number[][] = [];
    for (const { anchor, target } of leg.held) {
      const p = this.#at(anchor, world, target);
      residual.push(...apply(target.fixes, p.clone().sub(target.point)).toArray());
      const columns = turns.map(({ axis, origin }) => apply(target.fixes, axis.clone().cross(p.clone().sub(origin))));
      for (const c of ["x", "y", "z"] as const) jacobian.push(columns.map((v) => v[c]));
    }
    const kept = (now: THREE.Vector3, keep: THREE.Vector3) => {
      residual.push(...now.clone().sub(keep).toArray());
      const columns = turns.map(({ axis }) => axis.clone().cross(now));
      for (const c of ["x", "y", "z"] as const) jacobian.push(columns.map((v) => v[c]));
    };
    const end = world.rotation[leg.joints.at(-1)!];
    for (const [local, normal] of leg.level) {
      const now = local.clone().applyQuaternion(end);
      residual.push(normal.dot(now));
      jacobian.push(turns.map(({ axis }) => normal.dot(axis.clone().cross(now))));
    }
    for (const [local, keep] of leg.keep) kept(local.clone().applyQuaternion(end), keep);
    return { residual, jacobian };
  }

  /**
   * Per angle of a limb: its axis in the world and the joint it turns about; the first joint composes its angles in
   * its parent's frame turned back by `carried`.
   */
  turns(world: World, leg: Limb, names: [number, string][], theta: number[], carried: THREE.Quaternion): Turn[] {
    const rig = this.#rig;
    const turns: Turn[] = [];
    for (const j of leg.joints) {
      const done = new THREE.Quaternion();
      const parent = world.rotation[rig.joints[j].parent].clone();
      if (j === leg.joints[0]) parent.multiply(carried.clone().invert());
      names.forEach(([k, name], i) => {
        if (k !== j) return;
        const axis = rig.joints[j].dof.find(([n]) => n === name)![1];
        turns.push({ axis: axis.clone().applyQuaternion(done).applyQuaternion(parent), origin: world.position[j] });
        done.multiply(new THREE.Quaternion().setFromAxisAngle(axis, THREE.MathUtils.degToRad(theta[i])));
      });
    }
    return turns;
  }
}

// ---- the steps of a limb's solve

/**
 * Steps from `theta` (degrees) towards the targets that `rows(theta)` gives (residuals, derivatives by radians), and
 * the rest of the way `toward(theta)` (radians), within `bounds(theta)` (low, high in degrees), as `Limbs.bend` takes
 * them (`_steps` in pipeline/limbs.py). The last `theta` and its residuals.
 */
export function steps(
  rows: (theta: number[]) => Rows,
  theta: number[],
  toward: (theta: number[]) => number[],
  bounds: (theta: number[]) => number[][],
) {
  let { residual, jacobian } = rows(theta);
  for (let s = 0; s < REACH_STEPS; s++) {
    const [lo, hi] = bounds(theta);
    const before = Math.max(norm(residual), REACH_SLACK);
    const svd = new Map<string, Decomposition>(); // the jacobian's, for every halving of this step
    let share = 1;
    let found: { step: number[]; after: Rows; longest: number } | null = null;
    // the whole step, else one towards a share of the targets and of the way
    for (let h = 0; h < REACH_HALVINGS && !found; h++, share /= 2) {
      const step = boundedStep(
        jacobian,
        residual.map((v) => share * v),
        toward(theta).map((v) => share * v),
        lo.map((v, k) => rad(v - theta[k])),
        hi.map((v, k) => rad(v - theta[k])),
        svd,
      );
      const longest = Math.max(...step.map(Math.abs));
      if (longest > REACH_LONGEST) continue;
      const after = rows(theta.map((v, k) => v + deg(step[k])));
      if (norm(after.residual) <= before || longest < REACH_STILL) found = { step, after, longest };
    }
    if (!found) break; // no step leaves the targets closer: they are as near as they come
    theta = theta.map((v, k) => v + deg(found.step[k]));
    ({ residual, jacobian } = found.after);
    if (found.longest < REACH_STILL) break;
  }
  return { theta, residual };
}

/** How far a limb's solve ends off, from its rows as `Limbs.bend` gives them. */
export function offOf(leg: Limb, residual: number[]): Off {
  let metres = -1;
  let anchor = "";
  leg.held.forEach((h, k) => {
    const off = norm(residual.slice(3 * k, 3 * k + 3));
    if (off > metres) [metres, anchor] = [off, h.anchor.name];
  });
  const places = 3 * leg.held.length;
  const chords = places + leg.level.length;
  let degrees = 0;
  // out of the plane it is level with, then off the direction it keeps
  for (const r of residual.slice(places, chords)) degrees = Math.max(degrees, deg(Math.asin(Math.min(1, Math.abs(r)))));
  for (let k = chords; k < residual.length; k += 3)
    degrees = Math.max(degrees, deg(2 * Math.asin(Math.min(1, norm(residual.slice(k, k + 3)) / 2))));
  return { metres, anchor, degrees };
}

/** What a limb that cannot reach misses, or null (`_problem` in pipeline/limbs.py). */
export function trouble(rig: Rig, missed: [Limb, Off][]): string | null {
  for (const [leg, { metres, anchor, degrees }] of missed) {
    const limb = rig.joints[leg.joints[0]].name;
    if (metres > REACH_MISS) {
      return `${limb} cannot reach: ${anchor} ends ${(metres * 1000).toFixed(1)} mm off its target within the limits`;
    }
    if (degrees > REACH_TURN) {
      const part = leg.knee === null ? "the hand" : "the sole";
      return `${limb} cannot reach: ${part} ends ${degrees.toFixed(1)} degrees off the turn its hold asks for`;
    }
  }
  return null;
}

/** A joint and every joint that hangs on it. */
export function subtree(rig: Rig, joint: number): Set<number> {
  const out = new Set([joint]);
  for (const j of rig.joints) if (out.has(j.parent)) out.add(j.index); // parents come before their children
  return out;
}
