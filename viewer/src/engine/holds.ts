// Where holds put the figure in one frame: the root translation that brings the held anchors onto their targets by
// least squares, the root's turn where a translation alone leaves a hold off, and the limbs that reach (limbs.ts) bent
// with the root (`placement` in pipeline/pose.py and `settle` in pipeline/limbs.py, checked against them:
// build/verify/holds.json). clipframes.ts runs a clip's frames.
import * as THREE from "three";
import { type M3, EYE, RCOND, ZERO, add, apply, crossing, decompose, lstsq, mul, pinvSym, rows, sub } from "./algebra";
import { type Limb, type Off, type Rows, Limbs, offOf, steps, subtree, trouble } from "./limbs";
import { rolled } from "./lying";
import { type Segment, centreOfMass, segmentsOf } from "./mass";
import type { Anchor as Place, AnchorSpec, Hold, Meta, Vec3 } from "./meta";
import { type Angles, type Rig, jointsNamed } from "./rig";

type World = ReturnType<Rig["world"]>;

export const MET = 1e-6; // metres: holds met this closely leave the figure as it is turned
const TURNS = 50; // Gauss-Newton steps at most
const TURN_CUT = 1e-3; // share of the greatest under which a turn counts as moving nothing held (pipeline/placing.py)
const STILL = 1e-12; // radians: a smaller step ends the solve, and so does one that leaves the worst hold no closer
const REBENDS = 12; // times at most that an arm of an own pose is bent again with the shoulder it takes along
const REBENT = 1e-5; // degrees: arms that turn less than that are at rest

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
  facing: THREE.Vector3 | null; // out of the body at the point, at rest
}

/** Where an anchor is held: on a point, on a line it may slide along, or on a plane. */
export interface Target {
  kind: "point" | "line" | "plane";
  point: THREE.Vector3;
  direction: THREE.Vector3 | null; // unit axis of a line, unit normal of a plane
  fixes: M3; // projector onto the directions in which the target holds a point
  prop?: string; // the prop of the setup (or `floor`) it comes from; none for a pin kept at its place
  tilt?: number; // on a ring: degrees it leans off its strap (engine/rings.ts)
}

export interface Held {
  anchor: Anchor;
  target: Target;
}

/** A hold as the debug state keeps it: the metadata's form, but a pin kept at its place is a point without a prop. */
export type SavedHold = Record<
  string,
  { kind: Target["kind"]; prop?: string; point: Vec3; axis?: Vec3; normal?: Vec3; tilt?: number }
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

/**
 * A turn on top of the root's rotation (`turned`) and the root translation; where legs reach, the local rotations
 * with the root turned and those legs bent to their held feet.
 */
export interface Placement {
  turn: THREE.Quaternion;
  root: Vec3;
  rotations?: THREE.Quaternion[];
}

const SETTLE = 1e-4; // metres: a limb further off its target than this has root and limbs solved together
const SOFT = 1e-3; // what a hold of a limb that reaches counts in the placement, beside holds no limb reaches
const UPRIGHT = 1; // degrees: an axis this near the plumb line is upright, and gravity turns a figure about it no way

const IDENTITY = new THREE.Quaternion();
const _m = new THREE.Matrix4();
const _v = new THREE.Vector3();
const rad = THREE.MathUtils.degToRad;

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

/** What each hold counts in a placement: little for those of `soft`, which limbs reach; alike where all or none are. */
export function weighed(held: Held[], soft: Set<string>): number[] {
  const weights = held.map(({ anchor }) => (soft.has(anchor.name) ? SOFT : 1));
  return Math.min(...weights) === SOFT && Math.max(...weights) === SOFT ? held.map(() => 1) : weights;
}

export class Holds {
  readonly anchors: Map<string, Anchor>;
  readonly rig: Rig;
  readonly limbs: Limbs;
  readonly segments: Segment[]; // the metadata's `masses`, if any
  readonly #surface?: Surface;

  /** `surface` is needed only for anchors that rest with their surface, and for the floor rule. */
  constructor(meta: Meta, rig: Rig, surface?: Surface) {
    this.rig = rig;
    this.#surface = surface;
    this.segments = segmentsOf(meta, rig);
    this.limbs = new Limbs(meta, rig, (anchor, world, on) => this.at(anchor, world, on));
    this.anchors = new Map();
    this.define(meta.anchors);
  }

  /** Adds places in the metadata's form: those of a motion file (`placesOf`) beside the metadata's own. */
  define(places: Record<string, Place>): void {
    const index = (joint: string) => {
      const j = this.rig.index.get(joint);
      if (j === undefined) throw new Error(`no joint ${joint}`);
      return j;
    };
    for (const [name, a] of Object.entries(places)) {
      this.anchors.set(name, {
        name,
        joint: a.joint === undefined ? null : index(a.joint),
        offset: new THREE.Vector3(...(a.offset ?? [0, 0, 0])),
        region: a.region.map(index),
        within: a.within ?? 0,
        facing: a.facing ? new THREE.Vector3(...a.facing) : null,
      });
    }
  }

  /**
   * The anchors and targets of a hold as the metadata gives it (or as the debug state keeps one). A place held on
   * another of the same body (`body`) moves nothing and is left out.
   */
  targets(hold: Hold | SavedHold): Targets {
    return Object.entries(hold).flatMap(([name, entry]): Targets => {
      const anchor = this.anchors.get(name);
      if (!anchor) throw new Error(`no anchor ${name}`);
      if (entry.kind === "body") return [];
      if (entry.kind === "pin") return [{ anchor, target: "pin" }];
      const direction = entry.kind === "line" ? entry.axis : entry.kind === "plane" ? entry.normal : null;
      const point = new THREE.Vector3(...entry.point);
      const target = toTarget(entry.kind, point, direction && new THREE.Vector3(...direction), entry.prop);
      if (entry.kind === "point" && entry.tilt !== undefined) target.tilt = entry.tilt;
      return [{ anchor, target }];
    });
  }

  /** Held places as the debug state keeps them; `targets` takes them back. */
  describe(held: Held[]): SavedHold {
    return Object.fromEntries(
      held.map(({ anchor, target: { kind, prop, point, direction, tilt } }) => {
        const d = direction?.toArray() as Vec3 | undefined;
        const along = d && (kind === "line" ? { axis: d } : { normal: d });
        const ring = tilt !== undefined && { tilt };
        return [anchor.name, { kind, ...(prop && { prop }), point: point.toArray() as Vec3, ...along, ...ring }];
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
   * `turn`. Without holds the lowest point rests `lift` metres above the floor. A figure held by its whole surface
   * alone on a level plane comes to rest on what touches it instead (`rest`), where the metadata lists `masses`.
   * `steps` caps the turn's steps below the pipeline's rule, for a quick look ahead (a drag tries many poses).
   */
  placement(
    q: THREE.Quaternion[],
    held: Held[],
    {
      lift = 0,
      near = [0, 0, 0] as Vec3,
      turn = IDENTITY,
      steps = TURNS,
      soft = new Set<string>(),
    }: { lift?: number; near?: Vec3; turn?: THREE.Quaternion; steps?: number; soft?: Set<string> } = {},
  ): Placement {
    if (!held.length) return { turn: new THREE.Quaternion(), root: [0, lift - this.#floor(q), 0] };
    if (this.lying(held)) return this.rest(q, held[0], near);
    const start = new THREE.Vector3(...near);
    const weights = weighed(held, soft);
    const fixes = held.map(({ target }, k) => target.fixes.map((v) => weights[k] * weights[k] * v));
    const A = fixes.reduce((s, m) => add(s, m), ZERO);
    const inverse = pinvSym(A);
    let r = turn.clone();
    let { root, points, pivot } = this.#translation(turned(q, r), held, fixes, start, A, inverse);
    let last = { off: Infinity, turn: r, root };
    const alike = Math.min(...weights) === Math.max(...weights);
    for (let step = 0; step < steps; step++) {
      const residual = held.map(({ target }, k) =>
        apply(target.fixes, points[k].clone().add(root).sub(target.point)).multiplyScalar(weights[k]),
      );
      const worst = Math.max(...residual.map((v) => v.length()));
      if (worst < MET * Math.min(...weights)) break; // a soft hold too is met to MET where the turn can meet it
      // how far off: the worst hold, or with soft holds all of them, which the soft ones barely move
      const off = alike ? worst : Math.sqrt(residual.reduce((s, v) => s + v.lengthSq(), 0));
      if (off >= last.off) {
        // no closer: a point that flips between two vertices, or the limit of what the turn can do
        ({ turn: r, root } = last);
        break;
      }
      last = { off, turn: r, root };
      // a small turn w about the root moves a held point p by w × (p - pivot), and the translation follows
      const moves = points.map((p) => crossing(p.clone().sub(pivot)));
      const follow = mul(
        inverse,
        held.reduce((s, _, k) => add(s, mul(fixes[k], moves[k])), ZERO),
      );
      const J = held.flatMap(({ target }, k) =>
        rows(mul(target.fixes, sub(moves[k], follow)).map((v) => weights[k] * v)),
      );
      const w = lstsq(
        J,
        residual.flatMap((v) => [v.x, v.y, v.z]),
        TURN_CUT,
      ).map((v) => -v);
      const angle = Math.hypot(...w);
      if (angle < STILL) break;
      const axis = new THREE.Vector3(w[0] / angle, w[1] / angle, w[2] / angle);
      r = new THREE.Quaternion().setFromAxisAngle(axis, angle).multiply(r).normalize();
      ({ root, points, pivot } = this.#translation(turned(q, r), held, fixes, start, A, inverse));
    }
    return { turn: r, root: root.toArray() as Vec3 };
  }

  /**
   * Whether `held` lays the figure on a level plane by its whole surface and nothing else (`body` on the floor), so
   * that it comes to rest on what touches the plane (`rest`); never without the metadata's `masses`.
   */
  lying(held: Held[]): boolean {
    if (held.length !== 1 || !this.segments.length) return false;
    const { anchor, target } = held[0];
    const whole = anchor.joint === null && anchor.region.length === this.rig.joints.length;
    return whole && target.kind === "plane" && target.direction!.y > 1 - 1e-9;
  }

  /**
   * Where a figure lying on the level plane of `target` with the surface of `anchor` comes to rest, as a body settles
   * (`rolled`). The root stays above `near`, at the height that keeps the lowest vertex on the plane. Worked out from
   * the frame's own tilt, never from the frame before, so a pose rests alike in every frame.
   */
  rest(q: THREE.Quaternion[], { anchor, target }: Held, near: Vec3 = [0, 0, 0]): Placement {
    if (!this.#surface) throw new Error(`anchor ${anchor.name} rests with its surface, and no surface was given`);
    const world = this.rig.world(q, near);
    const flat: number[] = [];
    posed(this.#surface(anchor.name), this.rig, world, (_, x, y, z) => flat.push(x, y, z));
    const c = centreOfMass(this.segments, world);
    const { R, T } = rolled(Float64Array.from(flat), c, target.point.y);
    const o = world.position[0]; // the root joint where the figure was set down
    const moved = o.clone().applyMatrix3(R).add(T).sub(o);
    const turn = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().setFromMatrix3(R));
    return { turn, root: [near[0], near[1] + moved.y, near[2]] };
  }

  /**
   * A pose shown by itself: where its holds put it, else on the floor, with the legs and arms of `reach` (thigh and
   * upper arm joints) bent to their held feet and hands (`settle` in the pipeline). A pin holds nothing here. Placed by
   * gravity (`plumb`), it then turns as a whole about the axis its hold leaves free until its centre of mass lies in
   * the upright plane through it (`plumb` in the pipeline). Throws where a limb cannot reach, or where the hold leaves
   * no such axis for `plumb`.
   */
  pose(q: THREE.Quaternion[], hold: Hold, lift = 0, reach: string[] = [], plumb = false): Placement {
    const fixed = this.targets(hold).filter((h): h is Held => h.target !== "pin");
    const placed = this.placement(q, fixed, { lift, soft: this.limbs.heldBy(reach, fixed) });
    const legs = this.limbs.legs(reach, fixed, this.rig.world(turned(q, placed.turn), placed.root), fixed);
    const out = legs.length ? this.settled(q, placed.turn, placed.root, fixed, legs) : placed;
    return plumb ? this.plumbed(q, out, fixed, legs).placed : out;
  }

  /**
   * The targets an own pose posed by hand is kept by: `held`, with the heel and ball of each leg of `reach` and the
   * anchor of each arm pinned where they are in `world`, on a plane or a line too, so that its feet and hands stay while
   * the figure moves above them, as in a clip.
   */
  pinned(held: Held[], reach: string[], world: World): Held[] {
    const own = this.limbs.heldBy(reach, held);
    return held.map(({ anchor, target }) =>
      own.has(anchor.name) && target.kind !== "point"
        ? { anchor, target: toTarget("point", this.at(anchor, world)) }
        : { anchor, target },
    );
  }

  /**
   * An own pose posed by hand: its named angles placed by `held` (from `pinned`) near `near`, with the `legs` that
   * reach bent to their feet and hands. The root's turn and the bent limbs go into the angles, so that they describe
   * what is shown. An arm bent to its hand turns the shoulder girdle along by the rhythm, which moves the shoulder, so
   * arms are bent again until their hands stay where they are held. `steps` caps the turn's steps, as in `placement`.
   */
  keep(angles: Angles, held: Held[], legs: Limb[], near: Vec3, steps?: number): { angles: Angles; root: Vec3 } {
    let kept = this.#keep(angles, held, legs, near, steps);
    for (let k = 0; k < REBENDS && legs.some((leg) => leg.girdle.length); k++) {
      const next = this.#keep(kept.angles, held, legs, kept.root, steps);
      const moved = legs.flatMap((leg) =>
        leg.joints.flatMap((j) => {
          const { name, dof } = this.rig.joints[j];
          return dof.map(([turn]) => Math.abs((next.angles[name]?.[turn] ?? 0) - (kept.angles[name]?.[turn] ?? 0)));
        }),
      );
      kept = next;
      if (Math.max(...moved) < REBENT) break;
    }
    return kept;
  }

  #keep(angles: Angles, held: Held[], legs: Limb[], near: Vec3, steps?: number): { angles: Angles; root: Vec3 } {
    const rig = this.rig;
    const solved = rig.solve(angles);
    const soft = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
    const { turn, root } = this.placement(solved, held, { near, steps, soft });
    const q = turned(solved, turn);
    const out = { ...angles };
    if (q !== solved) out[rig.joints[0].name] = rig.decompose(0, q[0]);
    if (legs.length) {
      const bent = this.limbs.bend(q, root, legs).rotations;
      // an arm's own rotation is read with the turn of the girdle that carries it (`Rig.anglesOf`)
      const named = legs.some((leg) => leg.girdle.length) ? rig.anglesOf(bent) : null;
      for (const { joints, girdle } of legs) {
        for (const j of joints)
          out[rig.joints[j].name] = girdle.length ? named![rig.joints[j].name] : rig.decompose(j, bent[j]);
      }
    }
    return { angles: out, root };
  }

  /** The frame placed with its limbs bent, as `settle` in the pipeline; throws where a limb cannot reach. */
  settled(q: THREE.Quaternion[], turn: THREE.Quaternion, root: Vec3, held: Held[], legs: Limb[]) {
    const bent = this.limbs.bend(turned(q, turn), root, legs);
    const settled =
      Math.max(...bent.missed.map(([, off]) => off.metres)) > SETTLE
        ? this.#whole(q, turn, root, held, legs, bent.angles)
        : { turn, root, ...bent };
    const problem = trouble(this.rig, settled.missed);
    if (problem) throw new Error(problem);
    return { turn: settled.turn, root: settled.root, rotations: settled.rotations };
  }

  // Root and limbs solved together (`_whole` in the pipeline): a turn of the figure on top of `turn` (a rotation
  // vector, its derivatives taken as at none) and a translation from `root`, both towards none, and the limbs' angles
  // towards the frame's own, a metre of the translation counting as a radian; the steps begin at the angles `bent` the
  // limbs reached alone. Holds no limb reaches are met as well. The turn is about the root joint, or where the holds
  // leave the figure a turn free (`#freeAxis`) about a point on its axis, so that the figure keeps there the
  // placement's turn, the frame before's.
  #whole(q: THREE.Quaternion[], turn: THREE.Quaternion, root: Vec3, held: Held[], legs: Limb[], bent: number[][]) {
    const rig = this.rig;
    const limbs = legs.map((leg) => this.limbs.limb(turned(q, turn), leg));
    const cuts = [0, 6];
    for (const limb of limbs) cuts.push(cuts.at(-1)! + limb.authored.length);
    const width = cuts.at(-1)!;
    const own = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
    const free = held.filter(({ anchor }) => !own.has(anchor.name)); // held by no limb that reaches
    const below = limbs.map((limb) => limb.names.map(([j]) => subtree(rig, j)));
    const eye = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
    const placed = rig.world(turned(q, turn), root);
    const centre = this.#freeAxis(placed, legs, free);
    const arm = centre && placed.position[0].clone().sub(centre); // from the centre to the root joint
    const angles = (x: number[]) => limbs.map((_, k) => x.slice(cuts[k + 1], cuts[k + 2]));
    const posed = (x: number[]) => {
      const rotation = new THREE.Vector3(rad(x[0]), rad(x[1]), rad(x[2]));
      const size = rotation.length();
      const spin = size ? new THREE.Quaternion().setFromAxisAngle(rotation.divideScalar(size), size) : null;
      const now = spin ? spin.clone().multiply(turn) : turn;
      let p = turned(q, now);
      limbs.forEach((limb, k) => (p = limb.posed(p, angles(x)[k])));
      const there: Vec3 = [root[0] + rad(x[3]), root[1] + rad(x[4]), root[2] + rad(x[5])];
      if (spin && arm) {
        // turned about the centre, not the root joint
        const shift = arm.clone().applyQuaternion(spin).sub(arm);
        there.forEach((v, i) => (there[i] = v + shift.getComponent(i)));
      }
      return { now, there, p };
    };
    const rows = (x: number[]): Rows => {
      const { there, p } = posed(x);
      const world = rig.world(p, there);
      const pivot = centre ? centre.clone().add(new THREE.Vector3(rad(x[3]), rad(x[4]), rad(x[5]))) : world.position[0];
      const spins = eye.map((axis) => ({ axis, origin: pivot })); // the root's turn about the root joint, or the centre
      const residual: number[] = [];
      const jacobian: number[][] = [];
      const turnsOf = limbs.map((limb, k) => this.limbs.turns(world, limb.leg, limb.names, angles(x)[k], limb.carried));
      limbs.forEach((limb, k) => {
        const theta = angles(x)[k];
        const own = limb.rows(world, theta, spins, turnsOf[k]);
        own.jacobian.forEach((row, i) => {
          const full = new Array(width).fill(0);
          for (let c = 0; c < theta.length; c++) full[cuts[k + 1] + c] = row[c];
          for (let c = 0; c < 3; c++) full[c] = row[theta.length + c];
          const place = Math.floor(i / 3);
          if (place < limb.leg.held.length) {
            // held places move with the root's translation
            const fixes = limb.leg.held[place].target.fixes;
            for (let c = 0; c < 3; c++) full[3 + c] = fixes[3 * (i % 3) + c];
          }
          jacobian.push(full);
        });
        residual.push(...own.residual);
      });
      for (const { anchor, target } of free) {
        const point = this.at(anchor, world, target);
        const moving = anchor.joint !== null ? [anchor.joint] : anchor.region;
        const columns: THREE.Vector3[] = new Array(width).fill(null).map(() => new THREE.Vector3());
        eye.forEach((axis, c) => columns[c].copy(apply(target.fixes, axis.clone().cross(point.clone().sub(pivot)))));
        turnsOf.forEach((turns, k) => {
          turns.forEach(({ axis, origin }, i) => {
            if (moving.every((j) => below[k][i].has(j)))
              columns[cuts[k + 1] + i].copy(apply(target.fixes, axis.clone().cross(point.clone().sub(origin))));
          });
        });
        for (let r = 0; r < 3; r++) {
          const full = columns.map((v) => v.getComponent(r));
          for (let c = 0; c < 3; c++) full[3 + c] = target.fixes[3 * r + c];
          jacobian.push(full);
        }
        residual.push(...apply(target.fixes, point.clone().sub(target.point)).toArray());
      }
      return { residual, jacobian };
    };
    const toward = (x: number[]) =>
      [
        ...x.slice(0, 6).map((v) => -v),
        ...limbs.flatMap((limb, k) => limb.authored.map((a, i) => a - angles(x)[k][i])),
      ].map(rad);
    const bounds = (x: number[]) => {
      const parts = limbs.map((limb, k) => limb.bounds(angles(x)[k]));
      const far = new Array(6).fill(Infinity);
      return [
        [...far.map((v) => -v), ...parts.flatMap(([lo]) => lo)],
        [...far, ...parts.flatMap(([, hi]) => hi)],
      ];
    };
    const { theta: x, residual } = steps(rows, [0, 0, 0, 0, 0, 0, ...bent.flat()], toward, bounds);
    const { now, there, p } = posed(x);
    let rotations = p;
    const missed: [Limb, Off][] = [];
    let at = 0;
    for (const limb of limbs) {
      rotations = limb.eased(rotations);
      missed.push([limb.leg, offOf(limb.leg, residual.slice(at, at + limb.size))]);
      at += limb.size;
    }
    return { turn: now, root: there, rotations, missed };
  }

  // A point on the axis of a turn of the whole figure that keeps every place of the limbs `legs` and of the holds
  // `free` on its target, and every direction a limb keeps, the limbs as they are in `world` (the line through two
  // hands pinned on a bar, about which they roll): where every move the holds leave free turns the figure; null where
  // none is free or a translation is free too (`_free_axis` in the pipeline).
  #freeAxis(world: World, legs: Limb[], free: Held[]): THREE.Vector3 | null {
    const { moves, pivot } = this.#moves(world, legs, free);
    if (!moves.length) return null;
    const turning = decompose(
      moves.map((move) => [move[0], move[1], move[2]]),
      3,
    ).sizes.filter((size) => Math.sqrt(size) > 1e-6);
    if (turning.length < moves.length) return null;
    // the point that no free move moves: w × (c - pivot) + v = 0 for each
    const A: number[][] = [];
    const b: number[] = [];
    for (const move of moves) {
      const w = new THREE.Vector3(move[0], move[1], move[2]);
      A.push(...rows(crossing(w)).map((row) => row.map((value) => -value)));
      b.push(-move[3], -move[4], -move[5]);
    }
    return new THREE.Vector3(...lstsq(A, b)).add(pivot);
  }

  // The moves the holds leave free (`_free_moves` in the pipeline): each a small turn of the whole figure about the
  // root joint and a translation (six numbers) that move no place of the limbs `legs` and of the holds `free` off its
  // target and turn no direction a limb keeps, the limbs as they are in `world`; and the root joint.
  #moves(world: World, legs: Limb[], free: Held[]) {
    const pivot = world.position[0];
    const J: number[][] = [];
    const block = (turning: M3, moving: M3) => {
      for (let r = 0; r < 3; r++) J.push([...turning.slice(3 * r, 3 * r + 3), ...moving.slice(3 * r, 3 * r + 3)]);
    };
    for (const { anchor, target } of [...legs.flatMap((leg) => leg.held), ...free]) {
      const p = this.at(anchor, world, target);
      p.sub(apply(target.fixes, p.clone().sub(target.point))); // on the target
      block(mul(target.fixes, crossing(p.sub(pivot))), target.fixes); // how a turn and translation move it
    }
    for (const leg of legs) {
      const end = world.rotation[leg.joints.at(-1)!];
      for (const [local, normal] of leg.level) {
        J.push([...local.clone().applyQuaternion(end).cross(normal).toArray(), 0, 0, 0]);
      }
      for (const [, kept] of leg.keep) block(crossing(kept), ZERO);
    }
    const { v, sizes } = decompose(J, 6);
    const cut = RCOND * Math.sqrt(Math.max(...sizes));
    return { moves: v.filter((_, k) => Math.sqrt(sizes[k]) <= cut), pivot }; // turns (about the root joint), translations
  }

  // The one axis about which `held` and the limbs `legs` that reach leave the whole figure free to turn, the limbs as
  // they are in `world` (`plumb_axis` in the pipeline): a point on it and its direction, the largest component positive.
  // Throws where they leave no turn free, more than one, one about an upright axis, or the figure free to slide across.
  #plumbAxis(world: World, legs: Limb[], held: Held[]): { point: THREE.Vector3; axis: THREE.Vector3 } {
    if (!held.length) throw new Error("plumb needs a hold: it turns the figure about the axis its holds leave free");
    const own = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
    const { moves, pivot } = this.#moves(
      world,
      legs,
      held.filter(({ anchor }) => !own.has(anchor.name)),
    );
    const turns = moves.map((move) => [move[0], move[1], move[2]]);
    const { v, sizes } = moves.length ? decompose(turns, 3) : { v: [], sizes: [] as number[] };
    const rank = sizes.filter((size) => Math.sqrt(size) > 1e-6).length;
    if (rank !== 1) throw new Error(`plumb: its holds leave ${rank ? "more than one turn" : "no turn"} free`);
    const [ax, ay, az] = v[sizes.indexOf(Math.max(...sizes))];
    const axis = new THREE.Vector3(ax, ay, az);
    const largest = [axis.x, axis.y, axis.z].reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a));
    axis.multiplyScalar(Math.sign(largest) / axis.length());
    if (Math.hypot(axis.x, axis.z) < Math.sin(THREE.MathUtils.degToRad(UPRIGHT))) {
      throw new Error("plumb: the turn its holds leave free is about an upright axis, which gravity does not turn");
    }
    // the free move that turns once about the axis and slides as no other does
    const share = turns.map((w) => w[0] * axis.x + w[1] * axis.y + w[2] * axis.z);
    const norm = share.reduce((s, x) => s + x * x, 0);
    const slide = new THREE.Vector3();
    moves.forEach((move, k) => slide.add(new THREE.Vector3(move[3], move[4], move[5]).multiplyScalar(share[k] / norm)));
    for (const [k, move] of moves.entries()) {
      const other = new THREE.Vector3(move[3], move[4], move[5]).addScaledVector(slide, -share[k]); // a free translation
      if (other.addScaledVector(axis, -other.dot(axis)).length() > 1e-6) {
        throw new Error("plumb: its holds leave the figure free to slide across the axis of its turn");
      }
    }
    // where w × (c - pivot) = -v for the turn w = axis and v its translation across it
    const across = slide.addScaledVector(axis, -slide.dot(axis));
    return { point: axis.clone().cross(across).add(pivot), axis };
  }

  /**
   * The placed frame `placed` (rotations `q` before its turn) turned as a whole about the axis its holds and limbs leave
   * free (`plumb` in the pipeline): by `angle` (radians) about the axis as `#plumbAxis` directs it, or without one by
   * the angle that puts the centre of mass in the upright plane through the axis, below it where it lies below as
   * placed or level with it, above where above. The limbs that reach stay as they are.
   */
  plumbed(q: THREE.Quaternion[], placed: Placement, held: Held[], legs: Limb[], angle?: number) {
    const world = this.rig.world(placed.rotations ?? turned(q, placed.turn), placed.root);
    const { point, axis } = this.#plumbAxis(world, legs, held);
    if (angle === undefined) {
      if (!this.segments.length) throw new Error("plumb needs the metadata's masses");
      const off = centreOfMass(this.segments, world).sub(point);
      off.addScaledVector(axis, -off.dot(axis));
      const up = new THREE.Vector3(0, 1, 0).addScaledVector(axis, -axis.y);
      up.multiplyScalar((off.dot(up) > 0 ? 1 : -1) / up.length());
      angle = Math.atan2(axis.dot(off.clone().cross(up)), off.dot(up));
    }
    const spin = new THREE.Quaternion().setFromAxisAngle(axis, angle);
    const arm = world.position[0].clone().sub(point); // from the axis to the root joint
    const shift = arm.clone().applyQuaternion(spin).sub(arm);
    const out: Placement = {
      turn: spin.clone().multiply(placed.turn),
      root: [placed.root[0] + shift.x, placed.root[1] + shift.y, placed.root[2] + shift.z],
    };
    if (placed.rotations) out.rotations = placed.rotations.map((r, j) => (j ? r : spin.clone().multiply(r)));
    return { placed: out, angle };
  }

  // Least-squares root translation for the holds (`fixes`: their projectors, weighted), with the held points before it
  // and the root joint.
  #translation(q: THREE.Quaternion[], held: Held[], fixes: M3[], near: THREE.Vector3, A: M3, inverse: M3) {
    const world = this.rig.world(q);
    const points = held.map(({ anchor, target }) => this.at(anchor, world, target));
    const b = held.reduce(
      (s, { target }, k) => s.add(apply(fixes[k], target.point.clone().sub(points[k]))),
      new THREE.Vector3(),
    );
    const root = apply(inverse, b.sub(apply(A, near.clone()))).add(near);
    return { root, points, pivot: world.position[0] };
  }

  #floor(q: THREE.Quaternion[]): number {
    const world = this.rig.world(q);
    return this.#lowest(FLOOR, world, new THREE.Vector3(0, 1, 0)).y;
  }

  // The posed surface point of a region furthest along -direction.
  #lowest(anchor: string, world: World, direction: THREE.Vector3): THREE.Vector3 {
    if (!this.#surface) throw new Error(`anchor ${anchor} rests with its surface, and no surface was given`);
    const best = new THREE.Vector3();
    let low = Infinity;
    posed(this.#surface(anchor), this.rig, world, (_, x, y, z) => {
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
 * The places a motion file adds (its `anchors`, as rig/anchors.yaml writes them), in the metadata's form: on a paired
 * joint, or with a point off the body's middle on another joint, `<name>_r` as written and `<name>_l` mirrored; a
 * region by joint, twins (the anchor's side) or chain, with the in-between joints of its joints. As `anchors.parse`
 * in the pipeline. A name of the metadata's is refused.
 */
export function placesOf(rig: Rig, meta: Meta, specs: Record<string, AnchorSpec> = {}): Record<string, Place> {
  const out: Record<string, Place> = {};
  for (const [name, spec] of Object.entries(specs)) {
    const where = `anchor ${name}`;
    if (name in meta.anchors || `${name}_r` in meta.anchors)
      throw new Error(`${where} is the rig's: a place of a file needs a name of its own`);
    if (spec.joint === undefined && !spec.region?.length) throw new Error(`${where} needs a joint or a region`);
    const middle = spec.joint !== undefined && rig.index.has(spec.joint) && !/_[rl]$/.test(spec.joint);
    const offMiddle = middle && (spec.at?.[0] ?? 0) !== 0;
    const on = spec.joint !== undefined ? [spec.joint] : spec.region!;
    const paired = on.every((joint) => rig.index.has(`${joint}_r`)) || offMiddle;
    for (const side of paired ? ["_r", "_l"] : [""]) {
      const flip = side === "_l" ? -1 : 1;
      const joint = spec.joint === undefined ? undefined : offMiddle ? spec.joint : spec.joint + side;
      if (joint !== undefined && !rig.index.has(joint)) throw new Error(`${where}: no joint '${spec.joint}'`);
      const region = new Set<number>();
      for (const part of spec.region ?? []) {
        for (const j of jointsNamed(rig, meta, part, side).map((n) => rig.index.get(n)!)) {
          region.add(j);
          // with the joints that move tissue for it: those in between and those that ride on its bone
          for (const k of rig.joints)
            if (k.ease?.of === j || (k.keeps !== undefined && k.parent === j)) region.add(k.index);
        }
      }
      const at = spec.at ?? [0, 0, 0];
      const facing =
        spec.facing && new THREE.Vector3(flip * spec.facing[0], spec.facing[1], spec.facing[2]).normalize();
      out[name + side] = {
        ...(joint !== undefined && { joint, offset: [flip * at[0] + 0, at[1], at[2]] as Vec3 }),
        region: [...region].sort((a, b) => a - b).map((j) => rig.joints[j].name),
        ...(spec.within && { within: spec.within }),
        ...(facing && { facing: facing.toArray().map((v) => v + 0) as Vec3 }),
      };
    }
  }
  return out;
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
