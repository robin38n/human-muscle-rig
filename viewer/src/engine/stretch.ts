// How far a pose lengthens each muscle and tendon: the length of its path through its attachments
// (`structures[].attachments`), posed, over its length at rest. The same as pipeline/stretch.py, checked
// against it.
import * as THREE from "three";
import type { Meta } from "./meta";
import { fromRotations, type Rig } from "./rig";

interface Wrap {
  joint: number;
  parent: number;
  radius: number;
  side: THREE.Vector3; // from the joint to where the path passes it at rest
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
  relaxed: number; // the longer of the lengths at rest and standing at ease
}

/** Within this cosine of square to the middle of the short way, the side blends the short way into the way round it. */
const BLEND = 0.1;
const IDENTITY = new THREE.Quaternion();
const _u = new THREE.Vector3();
const _v = new THREE.Vector3();
const _d = new THREE.Vector3();
const _q = new THREE.Quaternion();

const between = (x: THREE.Vector3, y: THREE.Vector3) => Math.acos(THREE.MathUtils.clamp(x.dot(y), -1, 1));

/**
 * Angle from p to q seen from c along the way the path takes: the short way while `side` lies towards it, from p via
 * the side to q once the side has turned behind it, and a linear blend of the two where it lies square to the middle
 * of the short way within BLEND.
 */
function roundSide(p: THREE.Vector3, q: THREE.Vector3, c: THREE.Vector3, side: THREE.Vector3): number {
  _u.subVectors(p, c).normalize();
  _v.subVectors(q, c).normalize();
  const short = between(_u, _v);
  const via = between(_u, side) + between(side, _v);
  const middle = _u.add(_v).length();
  const towards = middle > 1e-12 ? _u.dot(side) / middle : 0; // opposite points: every way is half a turn
  const held = THREE.MathUtils.clamp((BLEND - towards) / (2 * BLEND), 0, 1);
  return short + held * (via - short);
}

/**
 * Length from p to q past a sphere at c on `side` of it: the two points `roundSide` apart round c, the straight line
 * between them while it clears the sphere, else the tangents and the arc between them.
 */
export function wrapped(
  p: THREE.Vector3,
  q: THREE.Vector3,
  c: THREE.Vector3,
  radius: number,
  side: THREE.Vector3,
): number {
  const a = p.distanceTo(c);
  const b = q.distanceTo(c);
  if (Math.min(a, b) < 1e-9) return p.distanceTo(q);
  radius = Math.min(radius, a, b); // a point nearer to c than the sphere shrinks it: no jump
  const angle = roundSide(p, q, c, side);
  const touching = Math.acos(Math.min(radius / a, 1)) + Math.acos(Math.min(radius / b, 1));
  if (angle <= touching) return Math.sqrt(Math.max(a * a + b * b - 2 * a * b * Math.cos(angle), 0));
  const tangents = Math.sqrt(Math.max(a * a - radius * radius, 0)) + Math.sqrt(Math.max(b * b - radius * radius, 0));
  return tangents + radius * (angle - touching);
}

export class Stretch {
  /** Default for "stretched": the path at least this many times its relaxed length (`stretch.threshold`). */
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
        relaxed: 0,
        points: s.attachments!.map((a) => ({
          joint: index(a.joint),
          offset: new THREE.Vector3(...a.offset),
          wraps: (a.wraps ?? []).map((w) => ({
            joint: index(w.joint),
            parent: rig.joints[index(w.joint)].parent,
            radius: w.radius,
            side: new THREE.Vector3(...w.side),
          })),
        })),
      }));
    const rest = this.#lengths(rig.joints.map(() => new THREE.Quaternion()));
    const { stand } = meta.poses;
    const eased = stand ? this.#lengths(fromRotations(rig, stand.rotations)) : rest;
    this.#paths.forEach((path, i) => {
      path.rest = rest[i];
      path.relaxed = Math.max(rest[i], eased[i]);
    });
  }

  /** Posed length over rest length of every structure with attachments, for local joint rotations. */
  ratios(q: THREE.Quaternion[]): Map<string, number> {
    const lengths = this.#lengths(q);
    return new Map(this.#paths.map((path, i) => [path.id, lengths[i] / path.rest]));
  }

  /**
   * Palette cells of the structures that the pose lengthens to at least `threshold` times their relaxed length, each
   * with how far beyond: 0 at the threshold, 1 from `full` on (`stretch.full`; without it 1 throughout).
   */
  stretchedCells(q: THREE.Quaternion[]): Map<number, number> {
    const { threshold } = this;
    const lengths = this.#lengths(q);
    const out = new Map<number, number>();
    this.#paths.forEach((path, i) => {
      const ratio = lengths[i] / path.relaxed;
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
          total += wrapped(posed[i - 1], posed[i], position[w.joint], w.radius, side) - straight;
        }
      }
      return total;
    });
  }
}
