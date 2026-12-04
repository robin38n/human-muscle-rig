// Where holds put the figure: the root translation that brings the held anchors onto their targets by least
// squares, the root's turn where a translation alone leaves a hold off, and legs and arms that reach bent to their
// held feet and hands. The same as `placement`, `reach` and `settle` in pipeline/pose.py and `roots` in
// pipeline/anchors.py, checked against them (build/verify/holds.json).
import * as THREE from "three";
import type { Anchor as Place, AnchorSpec, Hold, Meta, PropSpec, Vec3 } from "./meta";
import type { Angles, Rig } from "./rig";
import { ringTargets } from "./rings";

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

/** A leg that bends to its held foot: thigh, shin and foot, where heel and ball are held, how its sole lies. */
export interface LegLimb {
  joints: [number, number, number];
  held: [Held, Held]; // the heel and the ball
  across: THREE.Vector3; // across the sole at rest: level and square to the line from heel to ball
  keep: THREE.Vector3 | null; // where neither is held on a plane: the across direction the sole keeps
}

/**
 * An arm that bends to its held hand: upper arm, forearm, its twist and hand, where the hand's anchor is held, and the
 * directions the hand keeps, each in the hand's own frame and in the world. `girdle`: the joints whose turn the upper
 * arm's own rotation takes back (the shoulder rhythm's).
 */
export interface ArmLimb {
  arm: true;
  joints: number[];
  held: [Held];
  keep: [THREE.Vector3, THREE.Vector3][];
  girdle: number[];
}

/** A limb that reaches: a leg or an arm (the name is from when only legs reached). */
export type Leg = LegLimb | ArmLimb;

/** A clip's legs and arms that reach, by their thigh and upper arm joints, each from `time` (seconds) until the next. */
export type Reach = { time: number; reach: string[] }[];

/** A clip's keys that stop, each by its time (seconds) with whether gravity places it (`plumb`). */
export type Plumb = { time: number; plumb: boolean }[];

/** A limb let go in frame `start`: until `end` (the next key's time) it keeps a share of the turn on its joints. */
type Fade = { leg: Leg; start: number; end: number; turns: Map<number, THREE.Quaternion> };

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
  let weights = held.map(({ anchor }) => (soft.has(anchor.name) ? SOFT : 1));
  if (Math.min(...weights) === SOFT && Math.max(...weights) === SOFT) weights = held.map(() => 1);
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

export const REACH_STEPS = 30; // steps of a limb's solve at most
const REACH_STILL = 1e-10; // radians: a smaller step ends it
const REACH_LONGEST = 0.2; // radians: a step that turns an angle further is shortened to this
const REACH_SLACK = 1e-3; // a step that leaves the targets further off than this and than before is halved
const REACH_HALVINGS = 12; // halvings of a step at most: a share of 1/4096 that comes no closer ends the solve
export const REACH_MISS = 0.005; // metres: a limb whose held anchor ends further off its target cannot reach it
export const REACH_TURN = 3; // degrees: nor one whose sole or hand ends further off the turn it keeps
const SETTLE = 1e-4; // metres: a limb further off its target than this has root and limbs solved together
const SOFT = 1e-3; // what a hold of a limb that reaches counts in the placement, beside holds no limb reaches
const KNEE_LOCK = 90; // degrees of knee flexion from which the shin turns its full range; straight it does not turn
export const REST_TOUCH = 1e-6; // metres: a vertex this near the plane touches it while a lying figure rolls
const REST_STEPS = 100; // rolls at most; each brings one more vertex down
const UPRIGHT = 1; // degrees: an axis this near the plumb line is upright, and gravity turns a figure about it no way

/** How far a limb's solve ends off: the worst held place, in metres, and the turn it keeps, in degrees. */
type Off = { metres: number; anchor: string; degrees: number };
type Rows = { residual: number[]; jacobian: number[][] };
type Turn = { axis: THREE.Vector3; origin: THREE.Vector3 };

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
  readonly #arm: string | null; // the upper arm, by which `reach` names an arm: the joint the shoulder rhythm drives
  readonly #girdle: string[]; // the joints the rhythm turns with it
  readonly #masses: { joint: number; share: number; offset: THREE.Vector3 }[]; // the metadata's `masses`, if any

  /** `surface` is needed only for anchors that rest with their surface, and for the floor rule. */
  constructor(meta: Meta, rig: Rig, surface?: Surface) {
    this.#rig = rig;
    this.#surface = surface;
    const rule = meta.drivers?.shoulder_rhythm;
    this.#arm = rule?.arm ?? null;
    this.#girdle = Object.keys(rule?.split ?? {}).map((target) => target.split(".")[0]);
    this.#masses = (meta.masses ?? []).map((m) => ({
      joint: rig.index.get(m.joint)!,
      share: m.share,
      offset: new THREE.Vector3(...m.offset),
    }));
    this.anchors = new Map();
    this.define(meta.anchors);
  }

  /** Adds places in the metadata's form: those of a motion file (`placesOf`) beside the metadata's own. */
  define(places: Record<string, Place>): void {
    const index = (joint: string) => {
      const j = this.#rig.index.get(joint);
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
    // the anchors that limbs reach count SOFT beside holds no limb reaches; alike where all or none are soft
    let weights = held.map(({ anchor }) => (soft.has(anchor.name) ? SOFT : 1));
    if (Math.min(...weights) === SOFT && Math.max(...weights) === SOFT) weights = held.map(() => 1);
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
    if (held.length !== 1 || !this.#masses.length) return false;
    const { anchor, target } = held[0];
    const whole = anchor.joint === null && anchor.region.length === this.#rig.joints.length;
    return whole && target.kind === "plane" && target.direction!.y > 1 - 1e-9;
  }

  /**
   * Where a figure lying on the level plane of `target` with the surface of `anchor` comes to rest, as a body settles
   * (`rest` in pipeline/pose.py). Set down on its lowest point in the tilt its own angles give it, the figure rolls
   * about the point of what touches the plane that lies nearest its centre of mass seen from above, or about the edge
   * of it on which that point lies, the way that lowers the centre of mass, until one more vertex comes down; and so
   * on until the centre of mass lies within the convex hull of what touches (every vertex within REST_TOUCH of the
   * plane) seen from above. The root stays above `near`, at the height that keeps the lowest vertex on the plane.
   * Worked out from the frame's own tilt, never from the frame before, so a pose rests alike in every frame.
   */
  rest(q: THREE.Quaternion[], { anchor, target }: Held, near: Vec3 = [0, 0, 0]): Placement {
    if (!this.#surface) throw new Error(`anchor ${anchor.name} rests with its surface, and no surface was given`);
    const world = this.#rig.world(q, near);
    const flat: number[] = [];
    posed(this.#surface(anchor.name), this.#rig, world, (_, x, y, z) => flat.push(x, y, z));
    const P = Float64Array.from(flat);
    const n = P.length / 3;
    const c = new THREE.Vector3();
    let total = 0;
    for (const { joint, share, offset } of this.#masses) {
      c.addScaledVector(offset.clone().applyQuaternion(world.rotation[joint]).add(world.position[joint]), share);
      total += share;
    }
    c.divideScalar(total);
    const height = target.point.y;
    const R = new THREE.Matrix3(); // the figure's move so far: x -> R x + T
    const T = new THREE.Vector3();
    const lower = () => {
      let low = Infinity;
      for (let i = 1; i < P.length; i += 3) low = Math.min(low, P[i]);
      const down = height - low;
      for (let i = 1; i < P.length; i += 3) P[i] += down;
      c.y += down;
      T.y += down;
    };
    lower();
    const touching = new Uint8Array(n);
    for (let s = 0; s < REST_STEPS; s++) {
      const touched: [number, number][] = [];
      for (let i = 0; i < n; i++) {
        touching[i] = P[3 * i + 1] < height + REST_TOUCH ? 1 : 0;
        if (touching[i]) touched.push([P[3 * i], P[3 * i + 2]]);
      }
      const tip = tipOver(hull2(touched), [c.x, c.z]);
      if (!tip) break;
      const p = new THREE.Vector3(tip.at[0], height, tip.at[1]);
      const out = new THREE.Vector3(c.x - p.x, 0, c.z - p.z); // level, from the pivot towards the centre of mass
      if (tip.along) {
        const along = new THREE.Vector3(tip.along[0], 0, tip.along[1]);
        out.addScaledVector(along, -out.dot(along));
      }
      out.normalize();
      let angle = Infinity; // the turn that brings the first vertex beyond the pivot down
      for (let i = 0; i < n; i++) {
        const u = (P[3 * i] - p.x) * out.x + (P[3 * i + 2] - p.z) * out.z;
        if (u > 1e-12 && !touching[i]) angle = Math.min(angle, Math.atan2(P[3 * i + 1] - height, u));
      }
      if (angle === Infinity) break;
      const axis = new THREE.Vector3(0, 1, 0).cross(out);
      const step = new THREE.Matrix3().setFromMatrix4(_m.makeRotationAxis(axis, angle));
      const v = new THREE.Vector3();
      for (let i = 0; i < n; i++) {
        v.set(P[3 * i], P[3 * i + 1], P[3 * i + 2])
          .sub(p)
          .applyMatrix3(step)
          .add(p);
        P.set([v.x, v.y, v.z], 3 * i);
      }
      c.sub(p).applyMatrix3(step).add(p);
      R.premultiply(step);
      T.sub(p).applyMatrix3(step).add(p);
      lower();
    }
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
    const placed = this.placement(q, fixed, { lift, soft: this.#heldBy(reach, fixed) });
    const legs = this.legs(reach, fixed, this.#rig.world(turned(q, placed.turn), placed.root), fixed);
    const out = legs.length ? this.#settled(q, placed.turn, placed.root, fixed, legs) : placed;
    return plumb ? this.#plumbed(q, out, fixed, legs).placed : out;
  }

  /**
   * Every frame of a clip, placed by its holds (`holds` of a clip in the metadata, in order of time), each
   * from the frame nearest its time until the next begins; holds that begin in the same frame begin there in turn. A
   * pin keeps its anchor where it was in that first frame: where the hold before had put it or, in the first hold,
   * where the other targets put it. In directions the holds leave free, each frame keeps the turn and translation of
   * the frame before. The legs and arms of `reach` are bent to their held feet and hands in every frame, a sole held
   * on points keeping its turn of the hold's first frame, a hand what `legs` says; heel and ball of a leg and the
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
   */
  clip(
    frames: THREE.Quaternion[][],
    holds: { time: number; hold: Hold }[],
    lift: number[],
    fps = 30,
    reach: Reach = [],
    keys: number[] = [],
    plumb: Plumb = [],
    props: PropSpec[] = [],
  ): Placement[] {
    return [...this.clipFrames(frames, holds, lift, fps, reach, keys, plumb, props)];
  }

  /**
   * `clip` a frame at a time, for a caller that shares the work out (the viewer, between the page's frames).
   *
   * `plumb`: the keys that stop, each with whether gravity places it, where some are (`_plumbed` in the pipeline): the
   * frame of such a key turns as a whole about the axis its holds leave free until its centre of mass lies in the
   * upright plane through it, the frame of a key that stops without it by none, and the frames between two keys by
   * (1 - u) times the one's angle and u times the other's, u = s² (3 - 2s), s the share of the frames from the one to
   * the other. A frame comes once the key that ends its run is placed. Throws, naming the frame, where a frame that
   * turns has no such axis.
   */
  *clipFrames(
    frames: THREE.Quaternion[][],
    holds: { time: number; hold: Hold }[],
    lift: number[],
    fps = 30,
    reach: Reach = [],
    keys: number[] = [],
    plumb: Plumb = [],
    props: PropSpec[] = [],
  ): Generator<Placement, void, undefined> {
    if (!plumb.some((stop) => stop.plumb)) {
      yield* this.#frames(frames, holds, lift, fps, reach, keys, props);
      return;
    }
    if (!holds.length) throw new Error("plumb needs a hold: it turns the figure about the axis its holds leave free");
    const at = plumb.map(({ time }) => Math.round(time * fps));
    const placedBy: [Held[], Leg[]][] = [];
    const placed: Placement[] = [];
    const angles: number[] = [];
    const plumbed = (f: number, angle?: number) => {
      try {
        const [held, legs] = placedBy[f] ?? [[], []];
        return this.#plumbed(frames[f], placed[f], held, legs, angle);
      } catch (problem) {
        throw new Error(`at ${(f / fps).toFixed(2)} s (frame ${f}): ${(problem as Error).message}`);
      }
    };
    let next = 0; // the next frame to come
    for (const frame of this.#frames(frames, holds, lift, fps, reach, keys, props, placedBy)) {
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
  *#frames(
    frames: THREE.Quaternion[][],
    holds: { time: number; hold: Hold }[],
    lift: number[],
    fps: number,
    reach: Reach,
    keys: number[],
    props: PropSpec[],
    placedBy?: [Held[], Leg[]][],
  ): Generator<Placement, void, undefined> {
    if (!holds.length) {
      for (const [f, q] of frames.entries()) yield this.placement(q, [], { lift: lift[f] });
      return;
    }
    const times = [...new Set([...holds, ...reach].map((h) => h.time))].sort((a, b) => a - b);
    const latest = <T extends { time: number }>(list: T[], time: number) => list.filter((h) => h.time <= time).at(-1);
    // holds that begin in the same frame begin there in turn
    const begins = new Map<number, { hold: Targets; reach: string[] }[]>();
    for (const time of times) {
      const now = latest(reach, time)?.reach ?? [];
      const at = holds.filter((h) => h.time === time);
      for (const { hold } of at.length ? at : [latest(holds, time)!]) {
        const f = Math.round(time * fps);
        begins.set(f, [...(begins.get(f) ?? []), { hold: this.targets(hold), reach: now }]);
      }
    }
    const rig = this.#rig;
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
            this.#fade(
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
          if (first) soft = this.#heldBy(begin.reach, hold);
          let { turn: was, root } = this.placement(q, before, { lift: lift[f], near, turn, soft });
          let posed = turned(q, was);
          // the first hold: feet and hands come down as the limbs that reach put them on its targets
          if (first) legs = this.legs(begin.reach, before, rig.world(posed, root), hold);
          // the limbs reach as in the hold before, so that feet and hands are where the pins take them
          if (legs.length) ({ turn: was, root, rotations: posed } = this.#settled(q, was, root, before, legs));
          if (first && takeoff) {
            // the centre of mass lands above where it took off, in the directions the landing's targets leave free
            const took = takeoff.out;
            const off = this.#centre(rig.world(took.rotations ?? turned(frames[takeoff.frame], took.turn), took.root));
            off.sub(this.#centre(rig.world(posed, root)));
            const free = apply(sub(EYE, fixedBy(before, soft)), off);
            root = [root[0] + free.x, root[1] + free.y, root[2] + free.z];
          }
          let world = rig.world(posed, root);
          const own = this.#heldBy(begin.reach, hold);
          if (!first) {
            // a hand or foot taken again by a limb that reaches comes down on its target
            const taken = hold.filter(
              (h): h is Held =>
                h.target !== "pin" && own.has(h.anchor.name) && !before.some(({ anchor }) => anchor === h.anchor),
            );
            const coming = this.legs(begin.reach, [...before, ...taken], world, hold).filter((leg) =>
              leg.held.some(({ anchor }) => taken.some((h) => h.anchor === anchor)),
            );
            if (coming.length) {
              const bent = this.#bend(posed, root, coming);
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
              .map(({ anchor }) => [anchor, pins.get(anchor) ?? toTarget("point", this.at(anchor, world))]),
          );
          fixed = hold.map(({ anchor, target }) => ({ anchor, target: pins.get(anchor) ?? (target as Target) }));
          legs = this.legs(begin.reach, fixed, world, hold);
          soft = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
          for (const leg of legs) reached.set(leg.joints[0], leg);
        }
        // the hands on rings that move between keys, where the rings are now
        const moved = props.length ? this.targets(ringTargets(holds, props, f, fps)) : [];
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
        const placed: Placement = this.placement(q, fixed, { lift: lift[f], near, turn, soft });
        // where the hold before had put the root, eased out by the next key where anchors are let go or taken on pins
        if (!flies && !takeoff && eased(start, fixed, made)) {
          const kept = this.placement(q, start, { lift: lift[f], near, turn, soft: startSoft });
          const shift = new THREE.Vector3(...kept.root).sub(new THREE.Vector3(...placed.root));
          shifts.push({ start: f, end: nextKey(keys, f, fps), shift: apply(fixedBy(fixed, soft), shift) });
        }
        const root = new THREE.Vector3(...placed.root);
        for (const { start, end, shift } of shifts) root.addScaledVector(shift, keep(f, start, end, fps));
        placed.root = root.toArray() as Vec3;
        shifts = shifts.filter(({ end }) => f / fps < end);
        if (legs.length || gone.length) {
          Object.assign(placed, this.#settled(q, placed.turn, placed.root, fixed, [...legs, ...gone]));
        }
        [near, turn] = [placed.root, placed.turn];
        if (placedBy) placedBy[f] = [fixed, legs];
        const ending = [...gone, ...(flies ? legs : [])];
        const firsts = new Set([...reaching, ...ending.map((leg) => leg.joints[0])]);
        fading = fading.filter(({ leg }) => !firsts.has(leg.joints[0]));
        for (const leg of ending) {
          const end = nextKey(keys, f, fps);
          const turns = new Map(
            leg.joints.map((j) => [j, placed.rotations![j].clone().multiply(q[j].clone().invert())]),
          );
          fading.push({ leg, start: f, end, turns });
        }
        const rotations = fading.some(({ start }) => start < f)
          ? this.#fade(placed.rotations ?? turned(q, placed.turn).map((r) => r.clone()), f, fps, fading)
          : (this.#fade([], f, fps, fading), placed.rotations);
        out = { turn: placed.turn, root: placed.root, ...(rotations && { rotations }) };
        if (takeoff) {
          yield* this.#flight(frames, air, takeoff, f, out, fps);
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
  #fade(rotations: THREE.Quaternion[], f: number, fps: number, fading: Fade[]): THREE.Quaternion[] {
    for (const { start, end, turns } of fading) {
      if (start >= f) continue;
      const share = keep(f, start, end, fps);
      for (const [j, d] of turns) {
        rotations[j] = new THREE.Quaternion().slerpQuaternions(IDENTITY, d, share).multiply(rotations[j]);
        for (const joint of this.#rig.joints) {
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
  *#flight(
    frames: THREE.Quaternion[][],
    air: THREE.Quaternion[][],
    takeoff: { frame: number; turn: THREE.Quaternion; out: Placement },
    landing: number,
    out: Placement,
    fps: number,
  ): Generator<Placement, void, undefined> {
    if (!this.#masses.length) throw new Error("a clip that flies needs the metadata's masses");
    const rig = this.#rig;
    const start = takeoff.frame;
    const posed = (f: number, p: Placement) => p.rotations ?? turned(frames[f], p.turn);
    const a = this.#centre(rig.world(posed(start, takeoff.out), takeoff.out.root));
    const b = this.#centre(rig.world(posed(landing, out), out.root));
    const span = (landing - start) / fps;
    for (const [k, own] of air.entries()) {
      const t = (k + 1) / fps;
      const turn = new THREE.Quaternion().slerpQuaternions(takeoff.turn, out.turn, t / span);
      const rotations = turned(own, turn);
      const centre = a
        .clone()
        .addScaledVector(b.clone().sub(a), t / span)
        .addScaledVector(GRAVITY, 0.5 * t * (t - span));
      const root = centre.sub(this.#centre(rig.world(rotations, [0, 0, 0])));
      yield { turn, root: root.toArray() as Vec3, rotations };
    }
  }

  // The centre of mass of a posed figure: the metadata's `masses`, each segment's centre carried by its joint.
  #centre(world: World): THREE.Vector3 {
    const c = new THREE.Vector3();
    let total = 0;
    for (const { joint, share, offset } of this.#masses) {
      c.addScaledVector(offset.clone().applyQuaternion(world.rotation[joint]).add(world.position[joint]), share);
      total += share;
    }
    return c.divideScalar(total);
  }

  /**
   * The targets an own pose posed by hand is kept by: `held`, with the heel and ball of each leg of `reach` and the
   * anchor of each arm pinned where they are in `world`, on a plane or a line too, so that its feet and hands stay while
   * the figure moves above them, as in a clip.
   */
  pinned(held: Held[], reach: string[], world: World): Held[] {
    const own = this.#heldBy(reach, held);
    return held.map(({ anchor, target }) =>
      own.has(anchor.name) && target.kind !== "point"
        ? { anchor, target: toTarget("point", this.at(anchor, world)) }
        : { anchor, target },
    );
  }

  /**
   * An own pose posed by hand: its named angles placed by `held` (from `pinned`) near `near`, with the `legs` that
   * reach bent to their feet and hands. The root's turn and the bent limbs go into the angles, so that they describe
   * what is shown (an arm's with its shoulder blade's, as `Rig.anglesOf` reads them). `steps` caps the turn's steps, as in
   * `placement`.
   */
  keep(angles: Angles, held: Held[], legs: Leg[], near: Vec3, steps?: number): { angles: Angles; root: Vec3 } {
    const rig = this.#rig;
    const solved = rig.solve(angles);
    const soft = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
    const { turn, root } = this.placement(solved, held, { near, steps, soft });
    const q = turned(solved, turn);
    const out = { ...angles };
    if (q !== solved) out[rig.joints[0].name] = rig.decompose(0, q[0]);
    if (legs.length) {
      const bent = this.reach(q, root, legs);
      const named = legs.some((leg) => "arm" in leg) ? rig.anglesOf(bent) : null;
      for (const leg of legs) {
        if ("arm" in leg)
          for (const j of [...leg.joints, ...leg.girdle]) out[rig.joints[j].name] = named![rig.joints[j].name];
        else for (const j of leg.joints) out[rig.joints[j].name] = rig.decompose(j, bent[j]);
      }
    }
    return { angles: out, root };
  }

  /**
   * The legs and arms of `reach` (thigh and upper arm joints) for the targets `fixed`, `world` placing the joints as they
   * are where the hold begins. A leg whose heel or ball holds nothing (a pin in a pose shown by itself), or an arm whose
   * hand holds nothing, is left out. `written`: the hold as written, where `fixed` pins what it holds on a plane or a line
   * (in a clip). An arm's hand keeps, of its turn in `world`: on a line, its angle to the line, free to roll about it;
   * on a plane it is not pinned to, its tilt to the plane, free to turn about its normal; else all of it.
   */
  legs(reach: string[], fixed: Held[], world: World, written: Targets = fixed): Leg[] {
    const rig = this.#rig;
    return reach.flatMap((name): Leg[] => {
      const side = name.slice(-2);
      if (this.#arm && name === this.#arm + side) {
        const hand = this.#hand(name, fixed, world, written);
        return hand ? [hand] : [];
      }
      const heel = fixed.find((h) => h.anchor.name === `heel${side}`);
      const ball = fixed.find((h) => h.anchor.name === `ball${side}`);
      if (!heel || !ball) return [];
      const child = (j: number) => rig.joints.findIndex((k) => k.parent === j && !k.ease);
      const thigh = rig.index.get(name)!;
      const joints: [number, number, number] = [thigh, child(thigh), child(child(thigh))];
      const at = ({ anchor }: Held) => anchor.offset.clone().add(rig.joints[anchor.joint!].position);
      const along = at(ball).sub(at(heel)).setY(0);
      const across = new THREE.Vector3(0, 1, 0).cross(along).normalize();
      const onPoints = heel.target.kind !== "plane" && ball.target.kind !== "plane";
      const keep = onPoints ? across.clone().applyQuaternion(world.rotation[joints[2]]) : null;
      return [{ joints, held: [heel, ball], across, keep }];
    });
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
   * targets and half the way is taken instead, and so on (`pose.reach` in the pipeline). It does not throw:
   * `pose` and `clip` do where a limb cannot reach.
   */
  reach(q: THREE.Quaternion[], root: Vec3, legs: Leg[]): THREE.Quaternion[] {
    return this.#bend(q, root, legs).rotations;
  }

  // Local rotations with the limbs bent, and per limb how far it ends off.
  #bend(q: THREE.Quaternion[], root: Vec3, legs: Leg[]) {
    let rotations = q.map((r) => r.clone());
    const missed: [Leg, Off][] = [];
    for (const leg of legs) {
      const limb = this.#limb(rotations, leg);
      const base = rotations;
      const rows = (theta: number[]) => limb.rows(this.#rig.world(limb.posed(base, theta), root), theta);
      const toward = (theta: number[]) => limb.authored.map((a, k) => rad(a - theta[k]));
      const [lo, hi] = limb.bounds(limb.authored);
      const start = limb.authored.map((a, k) => THREE.MathUtils.clamp(a, lo[k], hi[k]));
      const { theta, residual } = steps(rows, start, toward, limb.bounds);
      rotations = limb.eased(limb.posed(base, theta));
      missed.push([leg, offOf(leg, residual)]);
    }
    return { rotations, missed };
  }

  // The frame placed with its limbs bent, as `settle` in the pipeline; throws where a limb cannot reach.
  #settled(q: THREE.Quaternion[], turn: THREE.Quaternion, root: Vec3, held: Held[], legs: Leg[]) {
    const bent = this.#bend(turned(q, turn), root, legs);
    const settled =
      Math.max(...bent.missed.map(([, off]) => off.metres)) > SETTLE
        ? this.#whole(q, turn, root, held, legs)
        : { turn, root, ...bent };
    const problem = trouble(this.#rig, settled.missed);
    if (problem) throw new Error(problem);
    return { turn: settled.turn, root: settled.root, rotations: settled.rotations };
  }

  // Root and limbs solved together (`_whole` in the pipeline): a turn of the figure on top of `turn` (a rotation
  // vector, its derivatives taken as at none) and a translation from `root`, both towards none, and the limbs' angles
  // towards the frame's own, a metre of the translation counting as a radian. Holds no limb reaches are met as well.
  // The turn is about the root joint, or where the holds leave the figure a turn free (`#freeAxis`) about a point on
  // its axis, so that the figure keeps there the placement's turn, the frame before's.
  #whole(q: THREE.Quaternion[], turn: THREE.Quaternion, root: Vec3, held: Held[], legs: Leg[]) {
    const rig = this.#rig;
    const limbs = legs.map((leg) => this.#limb(turned(q, turn), leg));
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
      const turnsOf = limbs.map((limb, k) => this.#turns(world, limb.leg, limb.names, angles(x)[k], limb.carried));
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
    const start = [
      0,
      0,
      0,
      0,
      0,
      0,
      ...limbs.flatMap((limb) => {
        const [lo, hi] = limb.bounds(limb.authored);
        return limb.authored.map((a, k) => THREE.MathUtils.clamp(a, lo[k], hi[k]));
      }),
    ];
    const { theta: x, residual } = steps(rows, start, toward, bounds);
    const { now, there, p } = posed(x);
    let rotations = p;
    const missed: [Leg, Off][] = [];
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
  #freeAxis(world: World, legs: Leg[], free: Held[]): THREE.Vector3 | null {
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

  // The moves the holds leave free (`_moves` in the pipeline): each a small turn of the whole figure about the root
  // joint and a translation (six numbers) that move no place of the limbs `legs` and of the holds `free` off its target
  // and turn no direction a limb keeps, the limbs as they are in `world`; and the root joint.
  #moves(world: World, legs: Leg[], free: Held[]) {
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
      const plane = leg.held.find(({ target }) => target.kind === "plane")?.target.direction;
      if ("arm" in leg) for (const [, kept] of leg.keep) block(crossing(kept), ZERO);
      else if (plane) {
        // a sole on a plane keeps lying in it
        const sole = leg.across.clone().applyQuaternion(world.rotation[leg.joints[2]]);
        J.push([...sole.cross(plane).toArray(), 0, 0, 0]);
      } else block(crossing(leg.keep!), ZERO);
    }
    const { v, sizes } = decompose(J, 6);
    const cut = RCOND * Math.sqrt(Math.max(...sizes));
    return { moves: v.filter((_, k) => Math.sqrt(sizes[k]) <= cut), pivot }; // turns (about the root joint), translations
  }

  // The one axis about which `held` and the limbs `legs` that reach leave the whole figure free to turn, the limbs as
  // they are in `world` (`plumb_axis` in the pipeline): a point on it and its direction, the largest component positive.
  // Throws where they leave no turn free, more than one, one about an upright axis, or the figure free to slide across.
  #plumbAxis(world: World, legs: Leg[], held: Held[]): { point: THREE.Vector3; axis: THREE.Vector3 } {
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

  // The placed frame `placed` (rotations `q` before its turn) turned as a whole about the axis its holds and limbs leave
  // free (`plumb` in the pipeline): by `angle` (radians) about the axis as `#plumbAxis` directs it, or without one by
  // the angle that puts the centre of mass in the upright plane through the axis, below it where it lies below as
  // placed or level with it, above where above. The limbs that reach stay as they are.
  #plumbed(q: THREE.Quaternion[], placed: Placement, held: Held[], legs: Leg[], angle?: number) {
    const world = this.#rig.world(placed.rotations ?? turned(q, placed.turn), placed.root);
    const { point, axis } = this.#plumbAxis(world, legs, held);
    if (angle === undefined) {
      if (!this.#masses.length) throw new Error("plumb needs the metadata's masses");
      const off = this.#centre(world).sub(point);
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

  // A limb of `reach` set up on the local rotations `q` of a frame: its angles, their bounds and the frame's own.
  #limb(q: THREE.Quaternion[], leg: Leg) {
    const rig = this.#rig;
    const arm = "arm" in leg;
    const first = leg.joints[0];
    const carried = arm ? leg.girdle.reduce((c, g) => c.multiply(q[g]), new THREE.Quaternion()) : null;
    const names = leg.joints.flatMap((j) => rig.joints[j].dof.map(([name]) => [j, name] as [number, string]));
    // an arm's own rotation with its blade's turn, as the pose writes it
    const given = new Map(
      leg.joints.map((j) => [j, rig.decompose(j, carried && j === first ? carried.clone().multiply(q[j]) : q[j])]),
    );
    const authored = names.map(([j, name]) => given.get(j)![name] ?? 0);
    const [low, high] = [0, 1].map((k) => names.map(([j, name]) => rig.limit(j, name)[k]));
    let bounds: (theta: number[]) => number[][] = () => [low, high];
    if (!arm) {
      const bend = names.findIndex(([j, name]) => j === leg.joints[1] && name === "flexion");
      const twist = names.findIndex(([j, name]) => j === leg.joints[1] && name === "rotation");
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
      if (carried) p[first].premultiply(carried.clone().invert());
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
    const size = arm ? 3 * leg.held.length + 3 * leg.keep.length : 6 + (leg.keep ? 3 : 1);
    return { names, authored, bounds, posed, eased, rows, size, carried, leg };
  }

  // Residuals of a limb's held places and of the turn it keeps (a leg's flat sole, an arm's hand), and their
  // derivatives by its angles in radians, then by the turns `extra`.
  #reachRows(
    world: World,
    leg: Leg,
    names: [number, string][],
    theta: number[],
    carried: THREE.Quaternion | null,
    extra: Turn[],
    own = this.#turns(world, leg, names, theta, carried),
  ): Rows {
    const turns = [...own, ...extra];
    const residual: number[] = [];
    const jacobian: number[][] = [];
    for (const { anchor, target } of leg.held) {
      const p = this.at(anchor, world, target);
      residual.push(...apply(target.fixes, p.clone().sub(target.point)).toArray());
      const columns = turns.map(({ axis, origin }) => apply(target.fixes, axis.clone().cross(p.clone().sub(origin))));
      for (const c of ["x", "y", "z"] as const) jacobian.push(columns.map((v) => v[c]));
    }
    const kept = (now: THREE.Vector3, keep: THREE.Vector3) => {
      residual.push(...now.clone().sub(keep).toArray());
      const columns = turns.map(({ axis }) => axis.clone().cross(now));
      for (const c of ["x", "y", "z"] as const) jacobian.push(columns.map((v) => v[c]));
    };
    if ("arm" in leg) {
      const hand = world.rotation[leg.joints.at(-1)!];
      for (const [local, keep] of leg.keep) kept(local.clone().applyQuaternion(hand), keep);
      return { residual, jacobian };
    }
    const sole = leg.across.clone().applyQuaternion(world.rotation[leg.joints[2]]);
    const plane = leg.held.find(({ target }) => target.kind === "plane")?.target.direction;
    if (plane) {
      residual.push(plane.dot(sole));
      jacobian.push(turns.map(({ axis }) => plane.dot(axis.clone().cross(sole))));
    } else kept(sole, leg.keep!);
    return { residual, jacobian };
  }

  // Per angle of a limb: its axis in the world and the joint it turns about; an arm's first joint composes its angles
  // in its parent's frame turned back by `carried`.
  #turns(world: World, leg: Leg, names: [number, string][], theta: number[], carried: THREE.Quaternion | null): Turn[] {
    const rig = this.#rig;
    const turns: Turn[] = [];
    for (const j of leg.joints) {
      const done = new THREE.Quaternion();
      const parent = world.rotation[rig.joints[j].parent].clone();
      if (carried && j === leg.joints[0]) parent.multiply(carried.clone().invert());
      names.forEach(([k, name], i) => {
        if (k !== j) return;
        const axis = rig.joints[j].dof.find(([n]) => n === name)![1];
        turns.push({ axis: axis.clone().applyQuaternion(done).applyQuaternion(parent), origin: world.position[j] });
        done.multiply(new THREE.Quaternion().setFromAxisAngle(axis, THREE.MathUtils.degToRad(theta[i])));
      });
    }
    return turns;
  }

  // An arm limb for the upper arm `name` whose hand holds one of `fixed`, else null.
  #hand(name: string, fixed: Held[], world: World, written: Targets): ArmLimb | null {
    const rig = this.#rig;
    const limb = rig.index.get(name)!;
    const below = subtree(rig, limb);
    const held = fixed.filter(({ anchor }) => anchor.joint !== null && below.has(anchor.joint));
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
    return { arm: true, joints, held: [{ anchor, target }], keep, girdle };
  }

  // Names of the anchors of `hold` that the limbs of `reach` hold: heel and ball of a leg, the hand's of an arm.
  #heldBy(reach: string[], hold: Targets): Set<string> {
    const rig = this.#rig;
    const out = new Set<string>();
    for (const name of reach) {
      const side = name.slice(-2);
      if (this.#arm && name === this.#arm + side) {
        const below = subtree(rig, rig.index.get(name)!);
        for (const { anchor } of hold) if (anchor.joint !== null && below.has(anchor.joint)) out.add(anchor.name);
      } else for (const part of ["heel", "ball"]) out.add(part + side);
    }
    return out;
  }

  // Least-squares root translation for the holds (`fixes`: their projectors, weighted), with the held points before it
  // and the root joint.
  #translation(q: THREE.Quaternion[], held: Held[], fixes: M3[], near: THREE.Vector3, A: M3, inverse: M3) {
    const world = this.#rig.world(q);
    const points = held.map(({ anchor, target }) => this.at(anchor, world, target));
    const b = held.reduce(
      (s, { target }, k) => s.add(apply(fixes[k], target.point.clone().sub(points[k]))),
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
 * The places a motion file adds (its `anchors`, as rig/anchors.yaml writes them), in the metadata's form: on a paired
 * joint, or with a point off the body's middle on another joint, `<name>_r` as written and `<name>_l` mirrored; a
 * region by joint, twins (the anchor's side) or chain, with the in-between joints of its joints. As `anchors.parse`
 * in the pipeline. A name of the metadata's is refused.
 */
export function placesOf(rig: Rig, meta: Meta, specs: Record<string, AnchorSpec> = {}): Record<string, Place> {
  const joints = (name: string, side: string): string[] => {
    if (meta.chains?.[name]) return meta.chains[name];
    if (rig.index.has(name)) return [name];
    if (rig.index.has(`${name}_r`) && rig.index.has(`${name}_l`))
      return side ? [name + side] : [`${name}_r`, `${name}_l`];
    throw new Error(`no joint or chain called '${name}'`);
  };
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
        for (const j of joints(part, side).map((n) => rig.index.get(n)!)) {
          region.add(j);
          for (const k of rig.joints) if (k.ease?.of === j) region.add(k.index);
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

/**
 * Corners of the convex hull of 2-D points, counterclockwise; the two ends where they lie on a line, or the one
 * (`_hull` in pipeline/pose.py).
 */
export function hull2(points: [number, number][]): [number, number][] {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const unique = sorted.filter((p, i) => !i || p[0] !== sorted[i - 1][0] || p[1] !== sorted[i - 1][1]);
  if (unique.length < 3) return unique;
  const chain = (seq: [number, number][]) => {
    const out: [number, number][] = [];
    for (const p of seq) {
      while (out.length >= 2) {
        const [a, b] = [out.at(-2)!, out.at(-1)!];
        if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0) break;
        out.pop();
      }
      out.push(p);
    }
    return out.slice(0, -1);
  };
  return [...chain(unique), ...chain([...unique].reverse())];
}

/**
 * Where a figure that rests on `corners` (`hull2`) tips over with its centre of mass above `g`: null where `g` lies
 * within them; else the point of them nearest `g` and, where that lies within an edge, the edge's unit direction
 * (`_tip` in pipeline/pose.py).
 */
export function tipOver(
  corners: [number, number][],
  g: [number, number],
): { at: [number, number]; along: [number, number] | null } | null {
  const n = corners.length;
  const next = (k: number) => corners[(k + 1) % n];
  if (n >= 3 && corners.every((a, k) => (next(k)[0] - a[0]) * (g[1] - a[1]) - (next(k)[1] - a[1]) * (g[0] - a[0]) >= 0))
    return null;
  let best = { dist: Infinity, at: corners[0], along: null as [number, number] | null };
  for (let k = 0; k < (n >= 3 ? n : n - 1); k++) {
    const a = corners[k];
    const d = [next(k)[0] - a[0], next(k)[1] - a[1]];
    const length = Math.hypot(d[0], d[1]);
    const t = Math.min(1, Math.max(0, ((g[0] - a[0]) * d[0] + (g[1] - a[1]) * d[1]) / (length * length)));
    const at: [number, number] = [a[0] + t * d[0], a[1] + t * d[1]];
    const dist = Math.hypot(g[0] - at[0], g[1] - at[1]);
    if (dist < best.dist) best = { dist, at, along: t > 0 && t < 1 ? [d[0] / length, d[1] / length] : null };
  }
  return { at: best.at, along: best.along };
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

// ---- the steps of a limb's solve

const rad = THREE.MathUtils.degToRad;
const deg = THREE.MathUtils.radToDeg;
const norm = (v: number[]) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

/**
 * Steps from `theta` (degrees) towards the targets that `rows(theta)` gives (residuals, derivatives by radians), and
 * the rest of the way `toward(theta)` (radians), within `bounds(theta)` (low, high in degrees), as `Holds.reach` takes
 * them (`_steps` in pipeline/pose.py). The last `theta` and its residuals.
 */
function steps(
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

/** How far a limb's solve ends off, from its rows as `Holds.reach` gives them. */
function offOf(leg: Leg, residual: number[]): Off {
  let metres = -1;
  let anchor = "";
  leg.held.forEach((h, k) => {
    const off = norm(residual.slice(3 * k, 3 * k + 3));
    if (off > metres) [metres, anchor] = [off, h.anchor.name];
  });
  const rest = residual.slice(3 * leg.held.length);
  let degrees = 0;
  if (rest.length === 1)
    degrees = deg(Math.asin(Math.min(1, Math.abs(rest[0])))); // a sole held on a plane
  else
    for (let k = 0; k < rest.length; k += 3)
      degrees = Math.max(degrees, deg(2 * Math.asin(Math.min(1, norm(rest.slice(k, k + 3)) / 2))));
  return { metres, anchor, degrees };
}

/** What a limb that cannot reach misses, or null (`_problem` in pipeline/pose.py). */
function trouble(rig: Rig, missed: [Leg, Off][]): string | null {
  for (const [leg, { metres, anchor, degrees }] of missed) {
    const limb = rig.joints[leg.joints[0]].name;
    if (metres > REACH_MISS) {
      return `${limb} cannot reach: ${anchor} ends ${(metres * 1000).toFixed(1)} mm off its target within the limits`;
    }
    if (degrees > REACH_TURN) {
      const part = "arm" in leg ? "the hand" : "the sole";
      return `${limb} cannot reach: ${part} ends ${degrees.toFixed(1)} degrees off the turn its hold asks for`;
    }
  }
  return null;
}

/** A joint and every joint that hangs on it. */
function subtree(rig: Rig, joint: number): Set<number> {
  const out = new Set([joint]);
  for (const j of rig.joints) if (out.has(j.parent)) out.add(j.index); // parents come before their children
  return out;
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
 * The step that meets J step = -r by least squares and goes the rest of the way `toward`, within low..high: an
 * angle the step would take past a bound is set to it and the others step again. `svd` keeps the decompositions of
 * J's columns for the halvings of one step, which change only the right-hand side.
 */
function boundedStep(
  J: number[][],
  r: number[],
  toward: number[],
  low: number[],
  high: number[],
  svd = new Map<string, Decomposition>(),
): number[] {
  const n = toward.length;
  const free = new Array(n).fill(true);
  const step = new Array(n).fill(0);
  for (;;) {
    const columns = [...Array(n).keys()].filter((k) => free[k]);
    if (columns.length) {
      const rhs = r.map((v, i) => -v - J[i].reduce((s, x, k) => s + x * (free[k] ? toward[k] : step[k]), 0));
      const key = columns.join();
      let parts = svd.get(key);
      if (!parts)
        svd.set(
          key,
          (parts = decompose(
            J.map((row) => columns.map((k) => row[k])),
            columns.length,
          )),
        );
      const y = solved(parts, rhs);
      columns.forEach((k, c) => (step[k] = y[c] + toward[k]));
    }
    const out = columns.filter((k) => step[k] < low[k] - 1e-12 || step[k] > high[k] + 1e-12);
    if (!out.length) return step;
    for (const k of out) {
      step[k] = THREE.MathUtils.clamp(step[k], low[k], high[k]);
      free[k] = false;
    }
  }
}

/**
 * Least-squares solution of J x = r with the smallest norm, J given as rows of `n` (default 3): singular values
 * under RCOND times the largest count as zero (one-sided Jacobi, accurate for the small ones).
 */
export function lstsq(J: number[][], r: number[], n = 3): number[] {
  return solved(decompose(J, n), r);
}

/** J's columns turned orthogonal (one-sided Jacobi) with the turns, which `solved` takes for any right-hand side. */
interface Decomposition {
  cols: Float64Array[];
  v: Float64Array[]; // v[k]: column k of V
  sizes: number[];
}

function decompose(J: number[][], n: number): Decomposition {
  const m = J.length;
  const cols = Array.from({ length: n }, (_, c) => Float64Array.from(J, (row) => row[c]));
  const v = Array.from({ length: n }, (_, k) => {
    const column = new Float64Array(n);
    column[k] = 1;
    return column;
  });
  // a column this much smaller than the whole is noise (squares near underflow): its pairs never meet the test
  // below, turning it changes no other column, and the cut drops it at the end
  const negligible = cols.reduce((s, c) => s + dotOf(c, c), 0) * 1e-200;
  for (let sweep = 0; sweep < 60; sweep++) {
    let rotated = false;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const cp = cols[p];
        const cq = cols[q];
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let i = 0; i < m; i++) {
          alpha += cp[i] * cp[i];
          beta += cq[i] * cq[i];
          gamma += cp[i] * cq[i];
        }
        if (Math.min(alpha, beta) <= negligible || Math.abs(gamma) <= 1e-13 * Math.sqrt(alpha * beta)) continue;
        rotated = true;
        const zeta = (beta - alpha) / (2 * gamma);
        const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;
        rotatePair(cp, cq, c, s);
        rotatePair(v[p], v[q], c, s);
      }
    }
    if (!rotated) break;
  }
  const sizes = cols.map((c) => dotOf(c, c));
  return { cols, v, sizes };
}

// columns a and b turned by the angle of cosine c and sine s
function rotatePair(a: Float64Array, b: Float64Array, c: number, s: number) {
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    a[i] = c * x - s * y;
    b[i] = s * x + c * y;
  }
}

function dotOf(a: ArrayLike<number>, b: ArrayLike<number>) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function solved({ cols, v, sizes }: Decomposition, r: number[]): number[] {
  const n = cols.length;
  const cut = RCOND * Math.sqrt(Math.max(...sizes));
  const x = new Array(n).fill(0);
  cols.forEach((c, k) => {
    if (Math.sqrt(sizes[k]) <= cut) return;
    const share = dotOf(c, r) / sizes[k];
    for (let i = 0; i < n; i++) x[i] += v[k][i] * share;
  });
  return x;
}
