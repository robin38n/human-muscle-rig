import * as THREE from "three";
import { type Decomposition, apply, boundedStep } from "./algebra";
import type { Anchor, Held, Target, Targets } from "./holds";
import { Together, endAt } from "./limits";
import type { Meta, Vec3 } from "./meta";
import { type Rig, carriedBy } from "./rig";

type World = ReturnType<Rig["world"]>;

export interface Limb {
  joints: number[];
  held: Held[];
  keep: [THREE.Vector3, THREE.Vector3][];
  level: [THREE.Vector3, THREE.Vector3][];
  girdle: number[];
  knee: number | null;
  aligned?: boolean;
}

export const REACH_STEPS = 30;
const REACH_STILL = 1e-10;
const REACH_LONGEST = 0.2;
const REACH_SLACK = 1e-3;
const REACH_HALVINGS = 12;
export const REACH_MISS = 0.005;
export const REACH_TURN = 3;
const KNEE_LOCK = 90;

export type Off = { metres: number; anchor: string; degrees: number };
export type Bent = { rotations: THREE.Quaternion[]; missed: [Limb, Off][] };
export type Rows = { residual: number[]; jacobian: number[][] };
export type Turn = { axis: THREE.Vector3; origin: THREE.Vector3 };

const rad = THREE.MathUtils.degToRad;
const deg = THREE.MathUtils.radToDeg;
const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

export class Limbs {
  readonly arm: string | null;
  readonly #rig: Rig;
  readonly #meta: Meta;
  #together?: Together;
  readonly #at: (anchor: Anchor, world: World, on?: Target) => THREE.Vector3;

  constructor(meta: Meta, rig: Rig, at: (anchor: Anchor, world: World, on?: Target) => THREE.Vector3) {
    this.#rig = rig;
    this.#meta = meta;
    this.#at = at;
    this.arm = meta.drivers?.shoulder_rhythm?.arm ?? null;
  }

  isArm(joint: string): boolean {
    return this.arm !== null && joint === this.arm + joint.slice(-2);
  }

  check<T extends Bent>(placed: T, sliding = false, retry?: () => T | null): T {
    const problem = trouble(this.#rig, placed.missed);
    if (problem) throw new Error(problem);
    const excess = this.#past(placed, sliding);
    if (!excess) return placed;
    const aligned = retry?.();
    if (aligned && this.fitsBar(aligned)) return aligned;
    throw new Error(excess);
  }

  fitsBar(placed: Bent) {
    return !trouble(this.#rig, placed.missed) && !this.#past(placed, true);
  }

  #past({ rotations, missed }: Bent, sliding: boolean) {
    for (const [leg] of missed) {
      if (leg.knee !== null) continue;
      const [arm, fore] = leg.joints;
      const turn = carriedBy(leg.girdle, rotations).multiply(rotations[arm]);
      const elbow = this.#rig.decompose(fore, rotations[fore]).flexion ?? 0;
      this.#together ??= new Together(this.#rig, this.#meta);
      const rule = this.#together.armReach(arm, turn, elbow, sliding ? rotations : undefined);
      if (rule) return `${this.#rig.joints[arm].name} cannot reach: the arm exceeds ${rule}`;
    }
    return null;
  }

  holding(joint: string, anchors: Anchor[]): Anchor[] {
    const side = joint.slice(-2);
    if (!this.isArm(joint)) return anchors.filter((a) => a.name === `heel${side}` || a.name === `ball${side}`);
    const below = subtree(this.#rig, this.#rig.index.get(joint)!);
    return anchors.filter((a) => a.joint !== null && below.has(a.joint));
  }

  canReach(joint: string, anchors: Anchor[]): boolean {
    return this.holding(joint, anchors).length === (this.isArm(joint) ? 1 : 2);
  }

  heldBy(reach: string[], hold: Targets): Set<string> {
    const anchors = hold.map((h) => h.anchor);
    return new Set(reach.flatMap((joint) => this.holding(joint, anchors)).map((a) => a.name));
  }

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
      const thigh = rig.index.get(name)!;
      const joints = [thigh, rig.child(thigh), rig.child(rig.child(thigh))];
      const at = ({ anchor }: Held) => anchor.offset.clone().add(rig.joints[anchor.joint!].position);
      const along = at(ball).sub(at(heel)).setY(0);
      const across = new THREE.Vector3(0, 1, 0).cross(along).normalize();
      const plane = [heel, ball].find(({ target }) => target.kind === "plane")?.target.direction;
      const level: Limb["level"] = plane ? [[across, plane]] : [];
      const keep: Limb["keep"] = plane ? [] : [[across, across.clone().applyQuaternion(world.rotation[joints[2]])]];
      return [{ joints, held: [heel, ball], keep, level, girdle: [], knee: joints[1] }];
    });
  }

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
        : source !== "pin" && source.tilt !== undefined
          ? []
          : kind === "plane" && target.kind === "plane"
            ? along(target.direction!)
            : [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0)].map((v): [THREE.Vector3, THREE.Vector3] => [
                v,
                v.clone().applyQuaternion(turn),
              ]);
    return { joints, held: [{ anchor, target }], keep, level: [], girdle: rig.girdle(limb), knee: null };
  }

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
      const { theta, residual } = steps(rows, start, toward, limb.bounds, limb.steady);
      rotations = limb.eased(limb.posed(base, theta));
      missed.push([leg, offOf(leg, residual)]);
      angles.push(theta);
    }
    return { rotations, missed, angles };
  }

  limb(q: THREE.Quaternion[], leg: Limb) {
    const rig = this.#rig;
    const first = leg.joints[0];
    const carried = carriedBy(leg.girdle, q);
    const names = leg.joints.flatMap((j) => rig.joints[j].dof.map(([name]) => [j, name] as [number, string]));
    const given = new Map(
      leg.joints.map((j) => [
        j,
        rig.decompose(j, j === first ? carried.clone().multiply(q[j]) : q[j], j !== first || !leg.aligned),
      ]),
    );
    const authored = names.map(([j, name]) => given.get(j)![name] ?? 0);
    const [low, high] = [0, 1].map((k) => names.map(([j, name]) => rig.limit(j, name)[k]));
    if (leg.aligned) {
      const across = names.findIndex(([j, name]) => j === first && name === "horizontal");
      if (across >= 0) low[across] = high[across] = 0;
    }
    const bend = names.findIndex(([j, name]) => j === leg.joints[1] && name === "flexion");
    low[bend] = Math.max(low[bend], Math.min(0, authored[bend]));
    let bounds: (theta: number[]) => number[][] = () => [low, high];
    let steady: (step: number[], theta: number[]) => void = () => {};
    if (leg.knee !== null) {
      const twist = names.findIndex(([j, name]) => j === leg.knee && name === "rotation");
      const kneeTurn = this.#kneeTurn(`${rig.joints[leg.knee].name}.rotation`);
      bounds = (theta) => {
        const share = Math.min(1, Math.max(0, theta[bend]) / KNEE_LOCK);
        const [least, most] = kneeTurn(theta[bend]);
        const lo = low.map((v, k) => (k === twist ? Math.max(v * share, least) : v));
        const hi = high.map((v, k) => (k === twist ? Math.min(v * share, most) : v));
        return [lo, hi];
      };
      steady = (step, theta) => {
        const [bent, turned] = [bend, twist].map((k) => theta[k] + deg(step[k]));
        const within = THREE.MathUtils.clamp(turned, ...kneeTurn(bent));
        if (within !== turned) step[twist] = rad(within - theta[twist]);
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
    const eased = (out: THREE.Quaternion[]) => rig.settled(out, leg.joints);
    const rows = (world: World, theta: number[], extra: Turn[] = [], own?: Turn[]) =>
      this.#reachRows(world, leg, names, theta, carried, extra, own);
    const size = 3 * leg.held.length + leg.level.length + 3 * leg.keep.length;
    return { names, authored, bounds, steady, posed, eased, rows, size, carried, leg };
  }

  #kneeTurn(turn: string): (bend: number) => [number, number] {
    const rules = this.#meta.jointRules?.rules.filter((rule) => rule.name === "knee_rotation") ?? [];
    const part = rules.flatMap(({ parts }) => parts).find(({ of }) => turn in of);
    if (!part?.min || !part.max) return () => [-Infinity, Infinity];
    const [[least], [most]] = [part.min, part.max];
    return (bend) => [endAt(least, bend), endAt(most, bend)];
  }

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

export function steps(
  rows: (theta: number[]) => Rows,
  theta: number[],
  toward: (theta: number[]) => number[],
  bounds: (theta: number[]) => number[][],
  steady: (step: number[], theta: number[]) => void,
) {
  let { residual, jacobian } = rows(theta);
  for (let s = 0; s < REACH_STEPS; s++) {
    const [lo, hi] = bounds(theta);
    const before = Math.max(norm(residual), REACH_SLACK);
    const svd = new Map<string, Decomposition>();
    let share = 1;
    let found: { step: number[]; after: Rows; longest: number } | null = null;
    for (let h = 0; h < REACH_HALVINGS && !found; h++, share /= 2) {
      const step = boundedStep(
        jacobian,
        residual.map((v) => share * v),
        toward(theta).map((v) => share * v),
        lo.map((v, k) => rad(v - theta[k])),
        hi.map((v, k) => rad(v - theta[k])),
        svd,
      );
      steady(step, theta);
      const longest = Math.max(...step.map(Math.abs));
      if (longest > REACH_LONGEST) continue;
      const after = rows(theta.map((v, k) => v + deg(step[k])));
      if (norm(after.residual) <= before * (1 + 1e-9) || longest < REACH_STILL) found = { step, after, longest };
    }
    if (!found) break;
    theta = theta.map((v, k) => v + deg(found.step[k]));
    ({ residual, jacobian } = found.after);
    if (found.longest < REACH_STILL) break;
  }
  return { theta, residual };
}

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
  for (const r of residual.slice(places, chords)) degrees = Math.max(degrees, deg(Math.asin(Math.min(1, Math.abs(r)))));
  for (let k = chords; k < residual.length; k += 3)
    degrees = Math.max(degrees, deg(2 * Math.asin(Math.min(1, norm(residual.slice(k, k + 3)) / 2))));
  return { metres, anchor, degrees };
}

function trouble(rig: Rig, missed: [Limb, Off][]): string | null {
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

export function subtree(rig: Rig, joint: number): Set<number> {
  const out = new Set([joint]);
  for (const j of rig.joints) if (out.has(j.parent)) out.add(j.index);
  return out;
}
