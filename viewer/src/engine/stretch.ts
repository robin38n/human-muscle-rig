// How far a pose lengthens each muscle and tendon: the length of its path through its attachments
// (`structures[].attachments`), posed, over its length at rest. The same as pipeline/stretch.py, checked
// against it.
import * as THREE from "three";
import type { Meta } from "./meta";
import type { Rig } from "./rig";

interface Wrap {
  joint: number;
  parent: number;
  radius: number;
  side: THREE.Vector3;
  angle: number; // radians between the two points at rest, seen from the joint, round `side`
}

interface Point {
  joint: number;
  offset: THREE.Vector3;
  wraps: Wrap[]; // joints the path turns round on its way here from the point before
}

interface Path {
  id: string;
  cell: number;
  points: Point[];
  rest: number;
}

const IDENTITY = new THREE.Quaternion();
const _u = new THREE.Vector3();
const _v = new THREE.Vector3();
const _d = new THREE.Vector3();
const _q = new THREE.Quaternion();

/** Angle between p and q seen from c, measured round `side`, and whether that is the long way round. */
function roundSide(p: THREE.Vector3, q: THREE.Vector3, c: THREE.Vector3, side: THREE.Vector3) {
  _u.subVectors(p, c).normalize();
  _v.subVectors(q, c).normalize();
  const angle = Math.acos(THREE.MathUtils.clamp(_u.dot(_v), -1, 1));
  const long = _u.add(_v).dot(side) < 0;
  return { angle: long ? 2 * Math.PI - angle : angle, long };
}

/** Distance from c to the segment p-q. */
function clearance(p: THREE.Vector3, q: THREE.Vector3, c: THREE.Vector3): number {
  const d = _u.subVectors(q, p);
  const t = THREE.MathUtils.clamp(_v.subVectors(c, p).dot(d) / Math.max(d.lengthSq(), 1e-24), 0, 1);
  return _v.copy(p).addScaledVector(d, t).distanceTo(c);
}

/**
 * Length from p to q round a sphere at c on `side` of it, once the bend has opened on that side beyond
 * `restAngle`; straight on the inside of a bend and where the segment clears the sphere on that side.
 */
export function wrapped(
  p: THREE.Vector3,
  q: THREE.Vector3,
  c: THREE.Vector3,
  radius: number,
  side: THREE.Vector3,
  restAngle: number,
): number {
  const straight = p.distanceTo(q);
  const a = p.distanceTo(c);
  const b = q.distanceTo(c);
  radius = Math.min(radius, a, b); // a point nearer to c than the sphere shrinks it: no jump to the straight length
  const { angle, long } = roundSide(p, q, c, side);
  if (angle <= restAngle || (!long && clearance(p, q, c) >= radius)) return straight;
  const arc = angle - Math.acos(Math.min(radius / a, 1)) - Math.acos(Math.min(radius / b, 1));
  const tangents = Math.sqrt(Math.max(a * a - radius * radius, 0)) + Math.sqrt(Math.max(b * b - radius * radius, 0));
  return Math.max(straight, tangents + radius * arc);
}

export class Stretch {
  /** Default for "stretched": the path at least this many times its rest length (`stretch.threshold`). */
  readonly threshold: number;
  /** From this ratio on the stretched colour is full (`stretch.full`). */
  readonly full: number;
  readonly #rig: Rig;
  readonly #paths: Path[];

  constructor(meta: Meta, rig: Rig) {
    this.#rig = rig;
    this.threshold = meta.stretch?.threshold ?? Infinity;
    this.full = meta.stretch?.full ?? this.threshold;
    const index = (name: string) => rig.index.get(name)!;
    this.#paths = meta.structures
      .filter((s) => s.attachments)
      .map((s) => ({
        id: s.id,
        cell: s.cell,
        rest: 0,
        points: s.attachments!.map((a) => ({
          joint: index(a.joint),
          offset: new THREE.Vector3(...a.offset),
          wraps: (a.wraps ?? []).map((w) => ({
            joint: index(w.joint),
            parent: rig.joints[index(w.joint)].parent,
            radius: w.radius,
            side: new THREE.Vector3(...w.side),
            angle: w.angle,
          })),
        })),
      }));
    const rest = this.#lengths(rig.joints.map(() => new THREE.Quaternion()));
    this.#paths.forEach((path, i) => (path.rest = rest[i]));
  }

  /** Posed length over rest length of every structure with attachments, for local joint rotations. */
  ratios(q: THREE.Quaternion[]): Map<string, number> {
    const lengths = this.#lengths(q);
    return new Map(this.#paths.map((path, i) => [path.id, lengths[i] / path.rest]));
  }

  /**
   * Palette cells of the structures that the pose lengthens to at least `threshold` times their rest length, each
   * with how far beyond: 0 at the threshold, 1 from `full` on (`stretch.full`; without it 1 throughout).
   */
  stretchedCells(q: THREE.Quaternion[], threshold = this.threshold): Map<number, number> {
    const lengths = this.#lengths(q);
    const out = new Map<number, number>();
    this.#paths.forEach((path, i) => {
      const ratio = lengths[i] / path.rest;
      if (ratio < threshold) return;
      out.set(path.cell, this.full > threshold ? Math.min((ratio - threshold) / (this.full - threshold), 1) : 1);
    });
    return out;
  }

  #lengths(q: THREE.Quaternion[]): number[] {
    const { rotation, position } = this.#rig.world(q);
    return this.#paths.map(({ points }) => {
      const posed = points.map((p) => p.offset.clone().applyQuaternion(rotation[p.joint]).add(position[p.joint]));
      let total = 0;
      for (let i = 1; i < posed.length; i++) {
        const straight = posed[i].distanceTo(posed[i - 1]);
        total += straight;
        for (const w of points[i].wraps) {
          // the side turns with the joint by half its rotation, as the tissue round it does
          _q.slerpQuaternions(IDENTITY, q[w.joint], 0.5).premultiply(rotation[w.parent]);
          const side = _d.copy(w.side).applyQuaternion(_q);
          total += wrapped(posed[i - 1], posed[i], position[w.joint], w.radius, side, w.angle) - straight;
        }
      }
      return total;
    });
  }
}
