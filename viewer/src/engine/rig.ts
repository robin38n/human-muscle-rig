// Posing by named rotations, with the rules the pipeline applies to its own poses (pipeline/pose.py,
// Motion.solve without `hang`): in-between joints, shoulder rhythm and the collarbone that follows the blade.
import * as THREE from "three";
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
}

interface Arm {
  arm: number;
  bone: THREE.Vector3; // rest direction of the upper arm
  girdle: { joint: number; dof: string; part: number }[];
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
      };
    });

    const rule = meta.drivers?.shoulder_rhythm;
    if (rule) {
      this.#rhythm = rule;
      for (const side of ["_r", "_l"]) {
        const arm = this.index.get(rule.arm + side)!;
        const bone = this.joints[this.#child(arm)].position.clone().sub(this.joints[arm].position).normalize();
        const girdle = Object.entries(rule.split).map(([target, part]) => {
          const [joint, dof] = target.split(".");
          return { joint: this.index.get(joint + side)!, dof, part };
        });
        this.#arms.push({ arm, bone, girdle });
      }
    }
    for (const f of meta.drivers?.follow ?? []) {
      for (const [side, flip] of [
        ["_r", 1],
        ["_l", -1],
      ] as const) {
        const joint = this.index.get(f.joint + side)!;
        const leader = this.index.get(f.of + side)!;
        if (this.joints[joint].parent !== this.joints[leader].parent) {
          throw new Error(`${f.joint + side} can only follow a joint with the same parent`);
        }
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
  solve(angles: Angles): THREE.Quaternion[] {
    const q = this.joints.map((j) => this.compose(j.index, angles[j.name]));
    if (this.#rhythm) {
      for (const arm of this.#arms) {
        const turn = this.#turn(arm, q[arm.arm]);
        const carried = new THREE.Quaternion();
        for (const g of [...arm.girdle].sort((a, b) => a.joint - b.joint)) {
          const driven = { ...angles[this.joints[g.joint].name] };
          driven[g.dof] = (driven[g.dof] ?? 0) + turn * g.part;
          this.compose(g.joint, driven, q[g.joint]);
          carried.multiply(q[g.joint]);
        }
        q[arm.arm].premultiply(carried.invert());
      }
    }
    for (const { joint, leader, point } of this.#follows) {
      const pivot = this.joints[leader].position;
      const moved = point.clone().sub(pivot).applyQuaternion(q[leader]).add(pivot);
      const origin = this.joints[joint].position;
      q[joint].setFromUnitVectors(point.clone().sub(origin).normalize(), moved.sub(origin).normalize());
    }
    for (const j of this.joints) {
      if (j.ease) q[j.index].slerpQuaternions(IDENTITY, q[j.ease.of], j.ease.share);
    }
    return q;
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
    const driven = new Set(this.#arms.flatMap((a) => [a.arm, ...a.girdle.map((g) => g.joint)]));
    for (const j of this.joints) {
      if (j.dof.length && !driven.has(j.index)) angles[j.name] = this.decompose(j.index, q[j.index]);
    }
    for (const arm of this.#arms) {
      // The arm was turned back by the girdle's rotation; undo that, then take the rhythm's share off the girdle.
      const carried = new THREE.Quaternion();
      for (const g of [...arm.girdle].sort((a, b) => a.joint - b.joint)) carried.multiply(q[g.joint]);
      const given = carried.multiply(q[arm.arm]);
      angles[this.joints[arm.arm].name] = this.decompose(arm.arm, given);
      const turn = this.#rhythm ? this.#turn(arm, given) : 0;
      for (const g of arm.girdle) {
        const name = this.joints[g.joint].name;
        angles[name] ??= this.decompose(g.joint, q[g.joint]);
        angles[name][g.dof] = (angles[name][g.dof] ?? 0) - turn * g.part;
      }
    }
    return angles;
  }

  /** Angles of one joint whose composition matches `target` best, preferring a solution inside the limits. */
  decompose(joint: number, target: THREE.Quaternion): Record<string, number> {
    const { dof } = this.joints[joint];
    if (dof.length === 1) {
      const [name, axis] = dof[0];
      return { [name]: wrap(2 * deg(Math.atan2(axis.x * target.x + axis.y * target.y + axis.z * target.z, target.w))) };
    }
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

  #child(joint: number): number {
    return this.joints.findIndex((j) => j.parent === joint && !j.ease);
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

function norm(v: number[]) {
  return Math.hypot(...v);
}

// Start points for fitting 2 to 4 angles: zero first, then a coarse grid.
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

/** Solve A x = b for a small dense system (Gaussian elimination with partial pivoting). */
export function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const pivot = M[c][c] || 1e-12;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / pivot;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / (M[r][r] || 1e-12);
  }
  return x;
}
