// Where holds put the figure: the root translation that brings the held anchors onto their targets by least
// squares, and the root's turn where a translation alone leaves a hold off. The same as `placement` in
// pipeline/pose.py and `roots` in pipeline/anchors.py, checked against them (build/verify/holds.json).
import * as THREE from "three";
import type { Hold, Meta, Vec3 } from "./meta";
import type { Rig } from "./rig";

type World = ReturnType<Rig["world"]>;
type M3 = number[]; // 3×3, row by row

export const MET = 1e-6; // metres: holds met this closely leave the figure as it is turned
const TURNS = 50; // Gauss-Newton steps at most
const STILL = 1e-12; // radians: a smaller step ends the solve, and so does one that leaves the worst hold no closer
const RCOND = 1e-9; // relative cut-off of the pseudo-inverses, as the pipeline's

/**
 * A place on the body: a point that moves with `joint`, or without one the surface bound mostly to `region`.
 * With `within`, the part of the region that close to the point rests on a plane instead of the point.
 */
export interface Anchor {
  name: string;
  joint: number | null;
  offset: THREE.Vector3;
  region: number[];
  within: number; // metres, 0 for none
}

/** Where an anchor is held: on a point, on a line it may slide along, or on a plane. */
export interface Target {
  kind: "point" | "line" | "plane";
  point: THREE.Vector3;
  direction: THREE.Vector3 | null; // unit axis of a line, unit normal of a plane
  fixes: M3; // projector onto the directions in which the target holds a point
  prop?: string; // the prop of the setup (or `floor`) it comes from; none for a pin kept at its place
}

export interface Held {
  anchor: Anchor;
  target: Target;
}

/** A hold as the debug state keeps it: the metadata's form, but a pin kept at its place is a point without a prop. */
export type SavedHold = Record<
  string,
  { kind: Target["kind"]; prop?: string; point: Vec3; axis?: Vec3; normal?: Vec3 }
>;

/** A hold of the metadata with its anchors looked up; a pin keeps its anchor where it was when the hold began. */
export type Targets = { anchor: Anchor; target: Target | "pin" }[];

/** Rest positions (x, y, z per point) of surface points with four joints and weights each. */
export interface Skin {
  positions: ArrayLike<number>;
  joints: ArrayLike<number>;
  weights: ArrayLike<number>;
}

/**
 * The surface points an anchor rests on a plane with, by its name: every vertex of its region, within `within`
 * of its point at rest where it has one; for `FLOOR`, those the floor rule sets down (the whole figure).
 */
export type Surface = (anchor: string) => Skin;

/** In place of an anchor's name: the surface of the floor rule (the pipeline takes every third vertex). */
export const FLOOR = "floor";

/** A turn on top of the root's rotation (`turned`) and the root translation. */
export interface Placement {
  turn: THREE.Quaternion;
  root: Vec3;
}

const IDENTITY = new THREE.Quaternion();
const _m = new THREE.Matrix4();
const _v = new THREE.Vector3();

export function toTarget(
  kind: Target["kind"],
  point: THREE.Vector3,
  direction: THREE.Vector3 | null = null,
  prop?: string,
): Target {
  const d = direction ?? new THREE.Vector3();
  const along = [d.x * d.x, d.x * d.y, d.x * d.z, d.y * d.x, d.y * d.y, d.y * d.z, d.z * d.x, d.z * d.y, d.z * d.z];
  const fixes = kind === "point" ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : kind === "plane" ? along : sub(EYE, along);
  return { kind, point, direction, fixes, ...(prop && { prop }) };
}

/** Local rotations with the root's turned by `turn`, applied on top of it. */
export function turned(q: THREE.Quaternion[], turn: THREE.Quaternion): THREE.Quaternion[] {
  if (turn.equals(IDENTITY)) return q;
  return q.map((r, i) => (i ? r : r.clone().premultiply(turn)));
}

export class Holds {
  readonly anchors: Map<string, Anchor>;
  readonly #rig: Rig;
  readonly #surface?: Surface;

  /** `surface` is needed only for anchors that rest with their surface, and for the floor rule. */
  constructor(meta: Meta, rig: Rig, surface?: Surface) {
    this.#rig = rig;
    this.#surface = surface;
    const index = (joint: string) => {
      const j = rig.index.get(joint);
      if (j === undefined) throw new Error(`no joint ${joint}`);
      return j;
    };
    this.anchors = new Map(
      Object.entries(meta.anchors).map(([name, a]) => [
        name,
        {
          name,
          joint: a.joint === undefined ? null : index(a.joint),
          offset: new THREE.Vector3(...(a.offset ?? [0, 0, 0])),
          region: a.region.map(index),
          within: a.within ?? 0,
        },
      ]),
    );
  }

  /** The anchors and targets of a hold as the metadata gives it (or as the debug state keeps one). */
  targets(hold: Hold | SavedHold): Targets {
    return Object.entries(hold).map(([name, entry]) => {
      const anchor = this.anchors.get(name);
      if (!anchor) throw new Error(`no anchor ${name}`);
      if (entry.kind === "pin") return { anchor, target: "pin" };
      const direction = entry.kind === "line" ? entry.axis : entry.kind === "plane" ? entry.normal : null;
      const point = new THREE.Vector3(...entry.point);
      const target = toTarget(entry.kind, point, direction && new THREE.Vector3(...direction), entry.prop);
      return { anchor, target };
    });
  }

  /** Held places as the debug state keeps them; `targets` takes them back. */
  describe(held: Held[]): SavedHold {
    return Object.fromEntries(
      held.map(({ anchor, target: { kind, prop, point, direction } }) => {
        const d = direction?.toArray() as Vec3 | undefined;
        const along = d && (kind === "line" ? { axis: d } : { normal: d });
        return [anchor.name, { kind, ...(prop && { prop }), point: point.toArray() as Vec3, ...along }];
      }),
    );
  }

  /** Where the anchor is for these joint world transforms: its point, or the part of its region lowest on a plane. */
  at(anchor: Anchor, world: World, on?: Target): THREE.Vector3 {
    const onPlane = on?.kind === "plane";
    if (anchor.joint !== null && !(anchor.within && onPlane)) {
      return anchor.offset.clone().applyQuaternion(world.rotation[anchor.joint]).add(world.position[anchor.joint]);
    }
    if (!onPlane) throw new Error(`anchor ${anchor.name} is a region: it can only rest on a plane`);
    return this.#lowest(anchor.name, world, on.direction!);
  }

  /**
   * Turn of the root and root translation that put the posed figure in its place: the translation brings the
   * held anchors onto their targets by least squares, and where that leaves one off by more than `MET`, the
   * root's rotation is solved with it (Gauss-Newton on a small turn about the root joint, the translation
   * solved anew for every step). In directions no target fixes the root stays at `near` and turned by
   * `turn`. Without holds the lowest point rests `lift` metres above the floor. `steps` caps the turn's steps
   * below the pipeline's rule, for a quick look ahead (a drag tries many poses).
   */
  placement(
    q: THREE.Quaternion[],
    held: Held[],
    {
      lift = 0,
      near = [0, 0, 0] as Vec3,
      turn = IDENTITY,
      steps = TURNS,
    }: { lift?: number; near?: Vec3; turn?: THREE.Quaternion; steps?: number } = {},
  ): Placement {
    if (!held.length) return { turn: new THREE.Quaternion(), root: [0, lift - this.#floor(q), 0] };
    const start = new THREE.Vector3(...near);
    const A = held.reduce((s, { target }) => add(s, target.fixes), ZERO);
    const inverse = pinvSym(A);
    let r = turn.clone();
    let { root, points, pivot } = this.#translation(turned(q, r), held, start, A, inverse);
    let last = { worst: Infinity, turn: r, root };
    for (let step = 0; step < steps; step++) {
      const residual = held.map(({ target }, k) => apply(target.fixes, points[k].clone().add(root).sub(target.point)));
      const worst = Math.max(...residual.map((v) => v.length()));
      if (worst < MET) break;
      if (worst >= last.worst) {
        // no closer: a point that flips between two vertices, or the limit of what the turn can do
        ({ turn: r, root } = last);
        break;
      }
      last = { worst, turn: r, root };
      // a small turn w about the root moves a held point p by w × (p - pivot), and the translation follows
      const moves = points.map((p) => crossing(p.clone().sub(pivot)));
      const follow = mul(
        inverse,
        held.reduce((s, { target }, k) => add(s, mul(target.fixes, moves[k])), ZERO),
      );
      const J = held.flatMap(({ target }, k) => rows(mul(target.fixes, sub(moves[k], follow))));
      const w = lstsq(
        J,
        residual.flatMap((v) => [v.x, v.y, v.z]),
      ).map((v) => -v);
      const angle = Math.hypot(...w);
      if (angle < STILL) break;
      const axis = new THREE.Vector3(w[0] / angle, w[1] / angle, w[2] / angle);
      r = new THREE.Quaternion().setFromAxisAngle(axis, angle).multiply(r).normalize();
      ({ root, points, pivot } = this.#translation(turned(q, r), held, start, A, inverse));
    }
    return { turn: r, root: root.toArray() as Vec3 };
  }

  /** A pose shown by itself: where its holds put it, else on the floor. A pin holds nothing here. */
  pose(q: THREE.Quaternion[], hold: Hold, lift = 0): Placement {
    const fixed = this.targets(hold).filter((h): h is Held => h.target !== "pin");
    return this.placement(q, fixed, { lift });
  }

  /**
   * Every frame of a clip, placed by its holds (`holds` of a clip in the metadata, in order of time), each
   * from the frame nearest its time until the next begins. A pin keeps its anchor where it was in that first
   * frame: where the hold before had put it or, in the first hold, where the other targets put it. In
   * directions the holds leave free, each frame keeps the turn and translation of the frame before. Without
   * holds every frame rests on the floor by itself, `lift[f]` metres above it.
   */
  clip(frames: THREE.Quaternion[][], holds: { time: number; hold: Hold }[], lift: number[], fps = 30): Placement[] {
    if (!holds.length) return frames.map((q, f) => this.placement(q, [], { lift: lift[f] }));
    const begins = new Map(holds.map(({ time, hold }) => [Math.round(time * fps), this.targets(hold)]));
    let fixed: Held[] = [];
    let pins = new Map<Anchor, Target>();
    let near: Vec3 = [0, 0, 0];
    let turn = new THREE.Quaternion();
    return frames.map((q, f) => {
      const hold = begins.get(f);
      if (hold) {
        const before = f ? fixed : hold.filter((h): h is Held => h.target !== "pin");
        const was = this.placement(q, before, { lift: lift[f], near, turn });
        const world = this.#rig.world(turned(q, was.turn), was.root);
        pins = new Map(
          hold
            .filter((h) => h.target === "pin")
            .map(({ anchor }) => [anchor, pins.get(anchor) ?? toTarget("point", this.at(anchor, world))]),
        );
        fixed = hold.map(({ anchor, target }) => ({ anchor, target: target === "pin" ? pins.get(anchor)! : target }));
      }
      const placed = this.placement(q, fixed, { lift: lift[f], near, turn });
      [near, turn] = [placed.root, placed.turn];
      return placed;
    });
  }

  // Least-squares root translation for the holds, with the held points before it and the root joint.
  #translation(q: THREE.Quaternion[], held: Held[], near: THREE.Vector3, A: M3, inverse: M3) {
    const world = this.#rig.world(q);
    const points = held.map(({ anchor, target }) => this.at(anchor, world, target));
    const b = held.reduce(
      (s, { target }, k) => s.add(apply(target.fixes, target.point.clone().sub(points[k]))),
      new THREE.Vector3(),
    );
    const root = apply(inverse, b.sub(apply(A, near.clone()))).add(near);
    return { root, points, pivot: world.position[0] };
  }

  #floor(q: THREE.Quaternion[]): number {
    const world = this.#rig.world(q);
    return this.#lowest(FLOOR, world, new THREE.Vector3(0, 1, 0)).y;
  }

  // The posed surface point of a region furthest along -direction.
  #lowest(anchor: string, world: World, direction: THREE.Vector3): THREE.Vector3 {
    if (!this.#surface) throw new Error(`anchor ${anchor} rests with its surface, and no surface was given`);
    const best = new THREE.Vector3();
    let low = Infinity;
    posed(this.#surface(anchor), this.#rig, world, (_, x, y, z) => {
      const along = x * direction.x + y * direction.y + z * direction.z;
      if (along < low) {
        low = along;
        best.set(x, y, z);
      }
    });
    return best;
  }
}

/**
 * The part of a surface that lies within `margin` metres of its lowest point along -direction in this pose:
 * all that can come to rest on the plane in poses near it, for a quick look ahead.
 */
export function nearPlane(skin: Skin, rig: Rig, world: World, direction: THREE.Vector3, margin: number): Skin {
  const along: number[] = [];
  let low = Infinity;
  posed(skin, rig, world, (i, x, y, z) => {
    along[i] = x * direction.x + y * direction.y + z * direction.z;
    low = Math.min(low, along[i]);
  });
  const out = { positions: [] as number[], joints: [] as number[], weights: [] as number[] };
  along.forEach((a, i) => {
    if (a > low + margin) return;
    for (let k = 0; k < 3; k++) out.positions.push(skin.positions[3 * i + k]);
    for (let k = 0; k < 4; k++) (out.joints.push(skin.joints[4 * i + k]), out.weights.push(skin.weights[4 * i + k]));
  });
  return out;
}

// Every point of a surface posed by linear blend skinning, without allocations per point.
function posed(skin: Skin, rig: Rig, world: World, visit: (i: number, x: number, y: number, z: number) => void) {
  const { positions, joints, weights } = skin;
  // per joint: rotation (column-major) and translation with the rest position taken off, posed = R v + T
  const R = new Float64Array(9 * world.rotation.length);
  const T = new Float64Array(3 * world.rotation.length);
  const m = new THREE.Matrix3();
  world.rotation.forEach((r, j) => {
    R.set(m.setFromMatrix4(_m.makeRotationFromQuaternion(r)).elements, 9 * j);
    const rest = _v.copy(rig.joints[j].position).applyMatrix3(m);
    T.set([world.position[j].x - rest.x, world.position[j].y - rest.y, world.position[j].z - rest.z], 3 * j);
  });
  for (let i = 0, n = positions.length / 3; i < n; i++) {
    const vx = positions[3 * i];
    const vy = positions[3 * i + 1];
    const vz = positions[3 * i + 2];
    let x = 0;
    let y = 0;
    let z = 0;
    for (let k = 4 * i; k < 4 * i + 4; k++) {
      const w = weights[k];
      if (!w) continue;
      const e = 9 * joints[k];
      const t = 3 * joints[k];
      x += w * (R[e] * vx + R[e + 3] * vy + R[e + 6] * vz + T[t]);
      y += w * (R[e + 1] * vx + R[e + 4] * vy + R[e + 7] * vz + T[t + 1]);
      z += w * (R[e + 2] * vx + R[e + 5] * vy + R[e + 8] * vz + T[t + 2]);
    }
    visit(i, x, y, z);
  }
}

// ---- small dense algebra

const EYE: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const ZERO: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
const add = (a: M3, b: M3): M3 => a.map((v, i) => v + b[i]);
const sub = (a: M3, b: M3): M3 => a.map((v, i) => v - b[i]);
const rows = (a: M3) => [a.slice(0, 3), a.slice(3, 6), a.slice(6, 9)];

function mul(a: M3, b: M3): M3 {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) out[3 * r + c] += a[3 * r + k] * b[3 * k + c];
  return out;
}

function apply(a: M3, v: THREE.Vector3): THREE.Vector3 {
  const { x, y, z } = v;
  return v.set(a[0] * x + a[1] * y + a[2] * z, a[3] * x + a[4] * y + a[5] * z, a[6] * x + a[7] * y + a[8] * z);
}

/** The matrix C with C w = w × d. */
const crossing = (d: THREE.Vector3): M3 => [0, d.z, -d.y, -d.z, 0, d.x, d.y, -d.x, 0];

/** Pseudo-inverse of a symmetric 3×3 matrix: eigenvalues under RCOND times the largest count as zero. */
export function pinvSym(a: M3): M3 {
  const { values, vectors } = eigenSym(a);
  const cut = RCOND * Math.max(...values.map(Math.abs));
  const out = new Array(9).fill(0);
  values.forEach((value, k) => {
    if (Math.abs(value) <= cut) return;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) out[3 * r + c] += (vectors[k][r] * vectors[k][c]) / value;
  });
  return out;
}

// Eigenvalues and unit eigenvectors of a symmetric 3×3 matrix (cyclic Jacobi).
function eigenSym(m: M3) {
  const a = [m.slice(0, 3), m.slice(3, 6), m.slice(6, 9)];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]; // v[r][k]: component r of eigenvector k
  for (let sweep = 0; sweep < 50; sweep++) {
    if (a[0][1] === 0 && a[0][2] === 0 && a[1][2] === 0) break;
    for (const [p, q] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      if (a[p][q] === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const [akp, akq] = [a[k][p], a[k][q]];
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const [apk, aqk] = [a[p][k], a[q][k]];
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
      }
      a[p][q] = a[q][p] = 0;
      for (let k = 0; k < 3; k++) {
        const [vkp, vkq] = [v[k][p], v[k][q]];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: [a[0][0], a[1][1], a[2][2]], vectors: [0, 1, 2].map((k) => v.map((row) => row[k])) };
}

/**
 * Least-squares solution of J x = r with the smallest norm, J given as rows of three: singular values under
 * RCOND times the largest count as zero (one-sided Jacobi, accurate for the small ones).
 */
export function lstsq(J: number[][], r: number[]): number[] {
  const cols = [0, 1, 2].map((c) => J.map((row) => row[c]));
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]; // v[k]: column k of V
  const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
  for (let sweep = 0; sweep < 60; sweep++) {
    let rotated = false;
    for (const [p, q] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      const [alpha, beta, gamma] = [dot(cols[p], cols[p]), dot(cols[q], cols[q]), dot(cols[p], cols[q])];
      if (Math.abs(gamma) <= 1e-13 * Math.sqrt(alpha * beta)) continue;
      rotated = true;
      const zeta = (beta - alpha) / (2 * gamma);
      const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
      const c = 1 / Math.sqrt(1 + t * t);
      const s = c * t;
      for (const m of [cols, v]) {
        const [mp, mq] = [m[p], m[q]];
        m[p] = mp.map((x, i) => c * x - s * mq[i]);
        m[q] = mp.map((x, i) => s * x + c * mq[i]);
      }
    }
    if (!rotated) break;
  }
  const sizes = cols.map((c) => dot(c, c));
  const cut = RCOND * Math.sqrt(Math.max(...sizes));
  const x = [0, 0, 0];
  cols.forEach((c, k) => {
    if (Math.sqrt(sizes[k]) <= cut) return;
    const share = dot(c, r) / sizes[k];
    for (let i = 0; i < 3; i++) x[i] += v[k][i] * share;
  });
  return x;
}
