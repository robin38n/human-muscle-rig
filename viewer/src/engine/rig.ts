// Posing by named rotations, with the rules the pipeline applies to its own poses (pipeline/pose.py,
// Motion.solve without `hang`): in-between joints, shoulder rhythm, the collarbone that follows the blade, and the
// joints that ride on a bone and keep the orientation of another joint.
import * as THREE from "three";
import { solveLinear } from "./algebra";
import type { Meta, Quat, Vec3 } from "./meta";

/** Angles in degrees: joint name → rotation name → angle. */
export type Angles = Record<string, Record<string, number>>;

export interface RigJoint {
  name: string;
  index: number;
  parent: number; // -1 for the root
  position: THREE.Vector3; // rest position in the world
  offset: THREE.Vector3; // rest position relative to the parent
  dof: [string, THREE.Vector3][]; // named axes, outermost first
  limits: Record<string, { limit: [number, number]; easy: [number, number] }>;
  ease?: { of: number; share: number };
  keeps?: number; // the joint whose orientation in the world it keeps, whatever its parent does
  driven: boolean; // turned by the shoulder rhythm alone: no pose names its rotations
}

/** An upper arm and what the shoulder rhythm turns with it. */
interface Arm {
  arm: number;
  bone: THREE.Vector3; // rest direction of the upper arm
  girdle: number[]; // the joints between the trunk and the arm, from the first on that the rhythm turns
  turns: Turned[];
}

/** What a degree of the shoulder rhythm adds to a rotation. */
export interface Turned {
  joint: number;
  dof: string;
  part: number;
}

const IDENTITY = new THREE.Quaternion();
const FREE: [number, number] = [-180, 180];
const _q = new THREE.Quaternion();
const _v = new THREE.Vector3();
const rad = THREE.MathUtils.degToRad;
const deg = THREE.MathUtils.radToDeg;

/** Wrap an angle in degrees to (-180, 180]. */
const wrap = (a: number) => a - 360 * Math.ceil((a - 180) / 360);

export class Rig {
  readonly joints: RigJoint[];
  readonly index: Map<string, number>;
  readonly #rhythm?: { from: number; share: number; limit: number };
  readonly #arms: Arm[] = [];
  readonly #follows: { joint: number; leader: number; point: THREE.Vector3 }[] = [];
  /** Rotations of driven joints that another of the same side brings with it: `share` of a degree for each of its. */
  readonly brought: { joint: string; dof: string; of: string; by: string; share: number }[] = [];

  constructor(meta: Meta) {
    this.index = new Map(meta.joints.map((j, i) => [j.name, i]));
    this.joints = meta.joints.map((j, i) => {
      const parent = j.parent === null ? -1 : this.index.get(j.parent)!;
      if (parent >= i) throw new Error(`joint ${j.name} comes before its parent`);
      const position = new THREE.Vector3(...j.position);
      const offset =
        parent < 0 ? position.clone() : position.clone().sub(new THREE.Vector3(...meta.joints[parent].position));
      return {
        name: j.name,
        index: i,
        parent,
        position,
        offset,
        dof: Object.entries(j.dof).map(
          ([name, axis]) => [name, new THREE.Vector3(...axis).normalize()] as [string, THREE.Vector3], // exported rounded
        ),
        limits: j.limits ?? {},
        ease: j.ease && { of: this.index.get(j.ease.of)!, share: j.ease.share },
        keeps: j.keeps === undefined ? undefined : this.index.get(j.keeps)!,
        driven: j.driven ?? false,
      };
    });

    const rule = meta.drivers?.shoulder_rhythm;
    if (rule) {
      this.#rhythm = rule;
      for (const side of ["_r", "_l"]) {
        const arm = this.index.get(rule.arm + side)!;
        const bone = this.joints[this.child(arm)].position.clone().sub(this.joints[arm].position).normalize();
        const turns = Object.entries(rule.split).map(([target, part]) => {
          const [joint, dof] = target.split(".");
          return { joint: this.index.get(joint + side)!, dof, part };
        });
        const girdle: number[] = [];
        const turned = new Set(turns.map((t) => t.joint));
        for (let j = this.joints[arm].parent; turned.size; j = this.joints[j].parent) {
          girdle.unshift(j);
          turned.delete(j);
        }
        this.#arms.push({ arm, bone, girdle, turns });
      }
    }
    for (const [target, sources] of Object.entries(meta.drivers?.with ?? {})) {
      const [joint, dof] = target.split(".");
      for (const [source, share] of Object.entries(sources)) {
        const [of, by] = source.split(".");
        for (const side of ["_r", "_l"]) this.brought.push({ joint: joint + side, dof, of: of + side, by, share });
      }
    }
    for (const f of meta.drivers?.follow ?? []) {
      for (const [side, flip] of [
        ["_r", 1],
        ["_l", -1],
      ] as const) {
        const joint = this.index.get(f.joint + side)!;
        const leader = this.index.get(f.of + side)!;
        let above = leader;
        while (above >= 0 && above !== this.joints[joint].parent) above = this.joints[above].parent;
        if (above < 0) throw new Error(`${f.joint + side} can only follow a joint below its own parent`);
        this.#follows.push({ joint, leader, point: new THREE.Vector3(f.point[0] * flip, f.point[1], f.point[2]) });
      }
    }
  }

  /** Hard range of a rotation in degrees; the root has none. */
  limit(joint: number, dof: string): [number, number] {
    return this.joints[joint].limits[dof]?.limit ?? FREE;
  }

  /** Range a joint covers by itself before its neighbours should help. */
  easy(joint: number, dof: string): [number, number] {
    return this.joints[joint].limits[dof]?.easy ?? FREE;
  }

  /** Rotation of one joint from its named angles: the axis rotations multiplied, outermost first. */
  compose(joint: number, angles?: Record<string, number>, out = new THREE.Quaternion()): THREE.Quaternion {
    out.identity();
    for (const [name, axis] of this.joints[joint].dof) {
      const a = angles?.[name];
      if (a) out.multiply(_q.setFromAxisAngle(axis, rad(a)));
    }
    return out;
  }

  /** Local rotations of all joints for a pose given as named angles. */
  solve(given: Angles): THREE.Quaternion[] {
    const angles = { ...given };
    for (const { joint, dof, of, by, share } of this.brought) {
      const own = angles[joint];
      angles[joint] = { ...own, [dof]: (own?.[dof] ?? 0) + share * (given[of]?.[by] ?? 0) };
    }
    const q = this.joints.map((j) => this.compose(j.index, angles[j.name]));
    if (this.#rhythm) {
      for (const arm of this.#arms) {
        const turn = this.#turn(arm, q[arm.arm]);
        const driven = new Map<number, Record<string, number>>();
        for (const { joint, dof, part } of arm.turns) {
          const own = driven.get(joint) ?? { ...angles[this.joints[joint].name] };
          own[dof] = (own[dof] ?? 0) + turn * part;
          driven.set(joint, own);
        }
        for (const [joint, own] of driven) this.compose(joint, own, q[joint]);
        q[arm.arm].premultiply(carriedBy(arm.girdle, q).invert()); // it keeps the direction it was given
      }
    }
    for (const { joint, leader, point } of this.#follows) {
      const moved = point.clone();
      for (let j = leader; j !== this.joints[joint].parent; j = this.joints[j].parent) {
        moved.sub(this.joints[j].position).applyQuaternion(q[j]).add(this.joints[j].position);
      }
      const origin = this.joints[joint].position;
      q[joint].setFromUnitVectors(point.clone().sub(origin).normalize(), moved.sub(origin).normalize());
    }
    return this.settled(q);
  }

  /**
   * `q` with the in-between joints (those of `of`, or all) at their shares of their joint's turn, and the joints that ride
   * on a bone turned back to the orientation they keep.
   */
  settled(q: THREE.Quaternion[], of?: number[]): THREE.Quaternion[] {
    for (const { index, ease } of this.joints) {
      if (ease && (!of || of.includes(ease.of))) q[index].slerpQuaternions(IDENTITY, q[ease.of], ease.share);
    }
    for (const { index, parent, keeps } of this.joints) {
      if (keeps !== undefined) q[index].copy(this.#between(q, parent, keeps));
    }
    return q;
  }

  /** The joints between the trunk and an upper arm that carry it, from the trunk outwards; none without a rhythm. */
  girdle(arm: number): number[] {
    return this.#arms.find((a) => a.arm === arm)?.girdle ?? [];
  }

  /** What a degree of the shoulder rhythm of an upper arm adds to which rotations. */
  turned(arm: number): Turned[] {
    return this.#arms.find((a) => a.arm === arm)?.turns ?? [];
  }

  /** The next joint of a limb: the first that hangs on `joint` and only moves tissue neither for it nor on its bone. */
  child(joint: number): number {
    return this.joints.findIndex((j) => j.parent === joint && !j.ease && j.keeps === undefined);
  }

  /** Degrees by which the shoulder rhythm turns the blade up under an upper arm turned by `rotation`; 0 without one. */
  rhythm(arm: string, rotation: THREE.Quaternion): number {
    const found = this.#arms.find((a) => a.arm === this.index.get(arm));
    return found && this.#rhythm ? this.#turn(found, rotation) : 0;
  }

  /** World rotation and position of every joint. */
  world(q: THREE.Quaternion[], rootTranslation: Vec3 = [0, 0, 0]) {
    const rotation: THREE.Quaternion[] = [];
    const position: THREE.Vector3[] = [];
    for (const j of this.joints) {
      if (j.parent < 0) {
        rotation.push(q[j.index].clone());
        position.push(j.offset.clone().add(_v.set(...rootTranslation)));
      } else {
        rotation.push(rotation[j.parent].clone().multiply(q[j.index]));
        position.push(j.offset.clone().applyQuaternion(rotation[j.parent]).add(position[j.parent]));
      }
    }
    return { rotation, position };
  }

  /** Named angles that reproduce the given local rotations (the inverse of `solve`). */
  anglesOf(q: THREE.Quaternion[]): Angles {
    const angles: Angles = {};
    const arms = new Set(this.#arms.map((a) => a.arm));
    for (const j of this.joints) {
      if (j.dof.length && !j.driven && !arms.has(j.index)) angles[j.name] = this.decompose(j.index, q[j.index]);
    }
    for (const arm of this.#arms) {
      // The arm was turned back by the girdle's rotation; undo that, then take the rhythm's share off what poses turn too.
      const given = carriedBy(arm.girdle, q).multiply(q[arm.arm]);
      angles[this.joints[arm.arm].name] = this.decompose(arm.arm, given);
      const turn = this.#rhythm ? this.#turn(arm, given) : 0;
      for (const { joint, dof, part } of arm.turns) {
        const own = angles[this.joints[joint].name];
        if (own) own[dof] = (own[dof] ?? 0) - turn * part;
      }
    }
    return angles;
  }

  /** Angles of one joint whose composition matches `target` best, preferring a solution inside the limits. */
  decompose(joint: number, given: THREE.Quaternion): Record<string, number> {
    const { dof } = this.joints[joint];
    const target = given.clone().normalize(); // a file rounds it: its length off 1 would count as a miss
    if (dof.length === 1) {
      const [name, axis] = dof[0];
      return { [name]: wrap(2 * deg(Math.atan2(axis.x * target.x + axis.y * target.y + axis.z * target.z, target.w))) };
    }
    if (dof.length === 2) return nearestOfTwo(dof, target);
    const names = dof.map(([name]) => name);
    // four rotations for three degrees of freedom (the upper arm's `horizontal`): the outermost stays 0 wherever
    // the other three meet the target exactly and inside their limits
    if (names.length > 3) {
      const inner = this.#search(joint, target, names.slice(1));
      if (inner.error < 1e-12 && inner.outside === 0) return { [names[0]]: 0, ...inner.angles };
    }
    return this.#search(joint, target, names).angles;
  }

  // Best fit of the named rotations of a joint to `target`, the others at 0.
  #search(joint: number, target: THREE.Quaternion, names: string[]) {
    const ranges = names.map((name) => this.limit(joint, name));
    let best: { theta: number[]; error: number; outside: number } | null = null;
    for (const seed of seeds(names.length)) {
      const theta = fit(this, joint, target, names, seed);
      const error = misfit(this, joint, target, names, theta);
      const outside = theta.reduce((s, a, i) => s + Math.max(0, ranges[i][0] - a, a - ranges[i][1]), 0);
      const better =
        !best ||
        error < best.error - 1e-9 ||
        (error < best.error + 1e-9 &&
          (outside < best.outside - 1e-6 || (outside <= best.outside + 1e-6 && norm(theta) < norm(best.theta))));
      if (better) best = { theta, error, outside };
      if (best && best.error < 1e-12 && best.outside === 0) break; // exact and allowed: good enough
    }
    const { theta, error, outside } = best!;
    return { angles: named(names, theta), error, outside };
  }

  // The rotation from the axes of joint `a` to those of joint `b`, from the local rotations of the joints between them.
  #between(q: THREE.Quaternion[], a: number, b: number): THREE.Quaternion {
    const out = new THREE.Quaternion();
    const down: number[] = [];
    while (a !== b) {
      if (a > b) {
        // parents come before their children: the later of the two hangs lower
        out.multiply(_q.copy(q[a]).invert());
        a = this.joints[a].parent;
      } else {
        down.push(b);
        b = this.joints[b].parent;
      }
    }
    for (const j of down.reverse()) out.multiply(q[j]);
    return out;
  }

  // Degrees the shoulder blade turns up (down when negative) for an arm moved by `armRotation` from its hanging direction.
  #turn(arm: Arm, armRotation: THREE.Quaternion): number {
    const { from, share, limit } = this.#rhythm!;
    const rhythm = (degrees: number) => THREE.MathUtils.clamp((degrees - from) * share, 0, limit);
    const direction = _v.copy(arm.bone).applyQuaternion(armRotation);
    const lifted = deg(Math.acos(THREE.MathUtils.clamp(arm.bone.dot(direction), -1, 1)));
    const behind = deg(Math.asin(THREE.MathUtils.clamp(-direction.z, 0, 1))); // behind the plane of the shoulders
    return rhythm(lifted) - 2 * rhythm(behind); // once to cancel the lift, once to turn the blade down
  }
}

/** The rotation that joints which hang on each other carry, outermost last. */
export function carriedBy(joints: number[], q: THREE.Quaternion[]): THREE.Quaternion {
  return joints.reduce((carried, j) => carried.multiply(q[j]), new THREE.Quaternion());
}

/** Local rotations as a pose of the metadata format: rotation by joint name. */
export function toRotations(rig: Rig, q: THREE.Quaternion[]): Record<string, Quat> {
  return Object.fromEntries(rig.joints.map((j) => [j.name, q[j.index].toArray() as Quat]));
}

/** Local rotations of a metadata pose, identity for joints it leaves out. */
export function fromRotations(rig: Rig, rotations: Record<string, Quat>): THREE.Quaternion[] {
  return rig.joints.map((j) =>
    rotations[j.name] ? new THREE.Quaternion(...rotations[j.name]).normalize() : new THREE.Quaternion(),
  );
}

/**
 * The joints a name stands for: a chain's, the joint itself, or the twins, with `side` the one of that side only.
 * A name that is none is refused, `where` before the message.
 */
export function jointsNamed(rig: Rig, meta: Meta, name: string, side = "", where = ""): string[] {
  if (meta.chains?.[name]) return meta.chains[name];
  if (rig.index.has(name)) return [name];
  if (rig.index.has(`${name}_r`) && rig.index.has(`${name}_l`))
    return side ? [name + side] : [`${name}_r`, `${name}_l`];
  throw new Error(`${where}no joint or chain called '${name}'`);
}

/**
 * The turns about two axes, the outer one first, that come nearest to `target`, which two seldom meet: there is one such
 * pair. The cosine of half the angle between them and the target is a sum of sines and cosines of the half angles; by
 * the sum and the difference of the angles it falls into two waves, and is greatest where both have their crest.
 */
function nearestOfTwo([[first, a], [second, b]]: RigJoint["dof"], target: THREE.Quaternion): Record<string, number> {
  const { x, y, z, w } = target;
  const turned = _v.set(x, y, z);
  const [byA, byB] = [turned.dot(a), turned.dot(b)];
  const byBoth = new THREE.Vector3().crossVectors(a, b).dot(turned) - a.dot(b) * w;
  const difference = Math.atan2(byA - byB, w + byBoth);
  const sum = Math.atan2(byA + byB, w - byBoth);
  return { [first]: wrap(deg(sum + difference)), [second]: wrap(deg(sum - difference)) };
}

function norm(v: number[]) {
  return Math.hypot(...v);
}

// Start points for fitting 3 or 4 angles: zero first, then a coarse grid.
function seeds(n: number): number[][] {
  const steps = [0, -90, 90, -150, 150, -45, 45];
  let out: number[][] = [[]];
  for (let i = 0; i < n; i++) out = out.flatMap((s) => steps.map((a) => [...s, a]));
  return out;
}

function quatDistance(a: THREE.Quaternion, b: THREE.Quaternion): number {
  return 1 - Math.abs(a.dot(b));
}

function misfit(rig: Rig, joint: number, target: THREE.Quaternion, names: string[], theta: number[]): number {
  return quatDistance(rig.compose(joint, named(names, theta)), target);
}

function named(names: string[], theta: number[]): Record<string, number> {
  return Object.fromEntries(names.map((name, i) => [name, theta[i]]));
}

// Gauss-Newton on the quaternion difference, angles in degrees.
function fit(rig: Rig, joint: number, target: THREE.Quaternion, names: string[], seed: number[]): number[] {
  const theta = [...seed];
  const n = theta.length;
  const residual = (t: number[]) => {
    const c = rig.compose(joint, named(names, t));
    const s = c.dot(target) < 0 ? -1 : 1;
    return [c.x - s * target.x, c.y - s * target.y, c.z - s * target.z, c.w - s * target.w];
  };
  for (let iter = 0; iter < 40; iter++) {
    const r = residual(theta);
    const r2 = r.reduce((s, v) => s + v * v, 0);
    if (r2 < 1e-24) break;
    const h = 1e-4;
    const J = theta.map((_, i) => {
      const plus = [...theta];
      plus[i] += h;
      return residual(plus).map((v, k) => (v - r[k]) / h);
    });
    // (Jᵀ J + μ I) δ = -Jᵀ r
    const A = J.map((ci) => J.map((cj) => ci.reduce((s, v, k) => s + v * cj[k], 0)));
    const g = J.map((ci) => -ci.reduce((s, v, k) => s + v * r[k], 0));
    for (let i = 0; i < n; i++) A[i][i] += 1e-9;
    const delta = solveLinear(A, g);
    let step = 1;
    while (step > 1e-4) {
      const trial = theta.map((v, i) => v + step * delta[i]);
      if (residual(trial).reduce((s, v) => s + v * v, 0) < r2) {
        theta.splice(0, n, ...trial);
        break;
      }
      step /= 2;
    }
    if (step <= 1e-4) break;
  }
  return theta.map(wrap);
}
