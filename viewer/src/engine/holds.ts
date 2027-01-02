import * as THREE from "three";
import { type M3, EYE, RCOND, ZERO, add, apply, crossing, decompose, lstsq, mul, pinvSym, rows, sub } from "./algebra";
import { type Bent, type Limb, type Off, type Rows, Limbs, offOf, steps, subtree } from "./limbs";
import { rolled } from "./lying";
import { type Segment, centreOfMass, segmentsOf } from "./mass";
import type { Anchor as Place, AnchorSpec, Hold, Meta, PropSpec, Vec3 } from "./meta";
import { type Angles, type Rig, jointsNamed } from "./rig";

type World = ReturnType<Rig["world"]>;

const MET = 1e-6;
const TURNS = 50;
const TURN_CUT = 1e-3;
const UNTURNED = 1e-7;
const CLOSER = 1 - 1e-9;
const TOGETHER = 1e-6;
const REBENDS = 12;
const REBENT = 1e-5;

export interface Anchor {
  name: string;
  joint: number | null;
  offset: THREE.Vector3;
  region: number[];
  within: number;
  facing: THREE.Vector3 | null;
}

export interface Target {
  kind: "point" | "line" | "plane";
  point: THREE.Vector3;
  direction: THREE.Vector3 | null;
  fixes: M3;
  prop?: string;
  tilt?: number;
  half?: Vec3;
}

export interface Held {
  anchor: Anchor;
  target: Target;
}

export type SavedHold = Record<
  string,
  { kind: Target["kind"]; prop?: string; point: Vec3; axis?: Vec3; normal?: Vec3; tilt?: number }
>;

export type Targets = { anchor: Anchor; target: Target | "pin" }[];

export interface Skin {
  positions: ArrayLike<number>;
  joints: ArrayLike<number>;
  weights: ArrayLike<number>;
}

export type Surface = (anchor: string) => Skin;

export const FLOOR = "floor";

export interface Placement {
  turn: THREE.Quaternion;
  root: Vec3;
  rotations?: THREE.Quaternion[];
}

const SETTLE = 1e-4;
const SOFT = 1e-3;
const UPRIGHT = 1;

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

export const halfOf = (size: Vec3) => size.map((s) => s / 2) as Vec3;

export const liesOver = ({ point, half }: Target, x: number, z: number) =>
  !half || (Math.abs(x - point.x) <= half[0] && Math.abs(z - point.z) <= half[2]);

export function turned(q: THREE.Quaternion[], turn: THREE.Quaternion): THREE.Quaternion[] {
  if (turn.equals(IDENTITY)) return q;
  return q.map((r, i) => (i ? r : r.clone().premultiply(turn)));
}

export function weighed(held: Held[], soft: Set<string>): number[] {
  const weights = held.map(({ anchor }) => (soft.has(anchor.name) ? SOFT : 1));
  return Math.min(...weights) === SOFT && Math.max(...weights) === SOFT ? held.map(() => 1) : weights;
}

export class Holds {
  readonly anchors: Map<string, Anchor>;
  readonly rig: Rig;
  readonly limbs: Limbs;
  readonly segments: Segment[];
  readonly #surface?: Surface;
  readonly #places = new Map<string, string>();

  constructor(meta: Meta, rig: Rig, surface?: Surface) {
    this.rig = rig;
    this.#surface = surface;
    this.segments = segmentsOf(meta, rig);
    this.limbs = new Limbs(meta, rig, (anchor, world, on) => this.at(anchor, world, on));
    this.anchors = new Map();
    this.define(meta.anchors);
  }

  define(places: Record<string, Place>): void {
    const index = (joint: string) => {
      const j = this.rig.index.get(joint);
      if (j === undefined) throw new Error(`no joint ${joint}`);
      return j;
    };
    for (const [name, a] of Object.entries(places)) {
      const place = JSON.stringify(a);
      if (this.#places.get(name) === place) continue;
      this.#places.set(name, place);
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

  targets(hold: Hold | SavedHold, props: PropSpec[] = []): Targets {
    return Object.entries(hold).flatMap(([name, entry]): Targets => {
      const anchor = this.anchors.get(name);
      if (!anchor) throw new Error(`no anchor ${name}`);
      if (entry.kind === "body") return [];
      if (entry.kind === "pin") return [{ anchor, target: "pin" }];
      const direction = entry.kind === "line" ? entry.axis : entry.kind === "plane" ? entry.normal : null;
      const point = new THREE.Vector3(...entry.point);
      const target = toTarget(entry.kind, point, direction && new THREE.Vector3(...direction), entry.prop);
      if (entry.kind === "point" && entry.tilt !== undefined) target.tilt = entry.tilt;
      const box = entry.kind === "plane" && props.find((p) => p.id === entry.prop);
      if (box && box.kind === "box") target.half = halfOf(box.size);
      return [{ anchor, target }];
    });
  }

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

  at(anchor: Anchor, world: World, on?: Target): THREE.Vector3 {
    const onPlane = on?.kind === "plane";
    if (anchor.joint !== null && !(anchor.within && onPlane)) {
      return anchor.offset.clone().applyQuaternion(world.rotation[anchor.joint]).add(world.position[anchor.joint]);
    }
    if (!onPlane) throw new Error(`anchor ${anchor.name} is a region: it can only rest on a plane`);
    return this.#lowest(anchor.name, world, on.direction!);
  }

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
      if (worst < MET * Math.min(...weights)) break;
      const off = alike ? worst : Math.sqrt(residual.reduce((s, v) => s + v.lengthSq(), 0));
      if (off >= CLOSER * last.off) {
        ({ turn: r, root } = last);
        break;
      }
      last = { off, turn: r, root };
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
      const axis = felt(r.clone().multiply(q[0]), w, UNTURNED);
      const angle = axis.length();
      if (angle < UNTURNED / 2) break;
      axis.multiplyScalar(1 / angle);
      r = new THREE.Quaternion().setFromAxisAngle(axis, angle).multiply(r).normalize();
      ({ root, points, pivot } = this.#translation(turned(q, r), held, fixes, start, A, inverse));
    }
    return { turn: r, root: root.toArray() as Vec3 };
  }

  lying(held: Held[]): boolean {
    if (held.length !== 1 || !this.segments.length) return false;
    const { anchor, target } = held[0];
    const whole = anchor.joint === null && anchor.region.length === this.rig.joints.length;
    return whole && target.kind === "plane" && target.direction!.y > 1 - 1e-9;
  }

  rest(q: THREE.Quaternion[], { anchor, target }: Held, near: Vec3 = [0, 0, 0]): Placement {
    if (!this.#surface) throw new Error(`anchor ${anchor.name} rests with its surface, and no surface was given`);
    const world = this.rig.world(q, near);
    const [flat, over]: number[][] = [[], []];
    posed(this.#surface(anchor.name), this.rig, world, (_, x, y, z) => {
      flat.push(x, y, z);
      if (liesOver(target, x, z)) over.push(x, y, z);
    });
    const c = centreOfMass(this.segments, world);
    const { R, T } = rolled(Float64Array.from(over.length ? over : flat), c, target.point.y);
    const o = world.position[0];
    const moved = o.clone().applyMatrix3(R).add(T).sub(o);
    const turn = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().setFromMatrix3(R));
    return { turn, root: [near[0], near[1] + moved.y, near[2]] };
  }

  pose(
    q: THREE.Quaternion[],
    hold: Hold,
    lift = 0,
    reach: string[] = [],
    plumb = false,
    props: PropSpec[] = [],
  ): Placement {
    const fixed = this.targets(hold, props).filter((h): h is Held => h.target !== "pin");
    const placed = this.placement(q, fixed, { lift, soft: this.limbs.heldBy(reach, fixed) });
    const legs = this.limbs.legs(reach, fixed, this.rig.world(turned(q, placed.turn), placed.root), fixed);
    const out = legs.length ? this.settled(q, placed.turn, placed.root, fixed, legs) : placed;
    return plumb ? this.plumbed(q, out, fixed, legs).placed : out;
  }

  pinned(held: Held[], reach: string[], world: World): Held[] {
    const own = this.limbs.heldBy(reach, held);
    return held.map(({ anchor, target }) =>
      own.has(anchor.name) && target.kind !== "point"
        ? { anchor, target: toTarget("point", this.at(anchor, world)) }
        : { anchor, target },
    );
  }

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
      const named = legs.some((leg) => leg.girdle.length) ? rig.anglesOf(bent) : null;
      for (const { joints, girdle } of legs) {
        for (const j of joints)
          out[rig.joints[j].name] = girdle.length ? named![rig.joints[j].name] : rig.decompose(j, bent[j]);
      }
    }
    return { angles: out, root };
  }

  settled(q: THREE.Quaternion[], turn: THREE.Quaternion, root: Vec3, held: Held[], legs: Limb[]) {
    const posed = turned(q, turn);
    const settled = this.reaching(
      posed,
      root,
      legs,
      (own) => {
        const bent = this.limbs.bend(posed, root, own);
        return Math.max(...bent.missed.map(([, off]) => off.metres)) > SETTLE
          ? this.#whole(q, turn, root, held, own, bent.angles)
          : { turn, root, ...bent };
      },
      held,
    );
    const straight = settled.missed.flatMap(([leg]) => (leg.aligned ? leg.joints[0] : []));
    return { turn: settled.turn, root: settled.root, rotations: settled.rotations, straight };
  }

  reaching<T extends Bent>(
    q: THREE.Quaternion[],
    root: Vec3,
    legs: Limb[],
    solve: (own: Limb[]) => T,
    held: Held[] = [],
  ): T {
    const slides = legs.some((leg) => leg.knee === null && leg.held.some(({ target }) => target.kind === "line"));
    if (!slides) return this.limbs.check(solve(legs));
    const aligned = () => {
      const along = this.#aligned(q, root, legs);
      return along && solve(along);
    };
    if (!held.some(({ target }) => target.kind === "plane")) return this.limbs.check(solve(legs), true, aligned);
    const straight = aligned();
    if (straight && this.limbs.fitsBar(straight)) return straight;
    return this.limbs.check(solve(legs), true);
  }

  #aligned(q: THREE.Quaternion[], root: Vec3, legs: Limb[]): Limb[] | null {
    const world = this.rig.world(q, root);
    const aligned = [];
    for (const leg of legs) {
      if (leg.knee !== null) {
        aligned.push(leg);
        continue;
      }
      const arm = leg.joints[0];
      const [low, high] = this.rig.limit(arm, "horizontal");
      if (low > 0 || high < 0) return null;
      const held = leg.held.map(({ anchor, target }) => {
        if (target.kind !== "line") return { anchor, target };
        const at = world.position[arm].clone();
        const off = apply(target.fixes, at.clone().sub(target.point));
        return { anchor, target: toTarget("point", at.sub(off)) };
      });
      aligned.push({ ...leg, held, aligned: true });
    }
    return aligned;
  }

  #whole(q: THREE.Quaternion[], turn: THREE.Quaternion, root: Vec3, held: Held[], legs: Limb[], bent: number[][]) {
    const rig = this.rig;
    const limbs = legs.map((leg) => this.limbs.limb(turned(q, turn), leg));
    const cuts = [0, 6];
    for (const limb of limbs) cuts.push(cuts.at(-1)! + limb.authored.length);
    const width = cuts.at(-1)!;
    const own = new Set(legs.flatMap((leg) => leg.held.map(({ anchor }) => anchor.name)));
    const free = held.filter(({ anchor }) => !own.has(anchor.name));
    const below = limbs.map((limb) => limb.names.map(([j]) => subtree(rig, j)));
    const eye = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
    const placed = rig.world(turned(q, turn), root);
    const centre = this.#freeAxis(placed, legs, free);
    const arm = centre && placed.position[0].clone().sub(centre);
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
        const shift = arm.clone().applyQuaternion(spin).sub(arm);
        there.forEach((v, i) => (there[i] = v + shift.getComponent(i)));
      }
      return { now, there, p };
    };
    const rows = (x: number[]): Rows => {
      const { there, p } = posed(x);
      const world = rig.world(p, there);
      const pivot = centre ? centre.clone().add(new THREE.Vector3(rad(x[3]), rad(x[4]), rad(x[5]))) : world.position[0];
      const spins = eye.map((axis) => ({ axis, origin: pivot }));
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
    const facing = turn.clone().multiply(q[0]);
    const steady = (step: number[], x: number[]) => {
      felt(facing, step, 1e-9).toArray(step);
      const [turns, moves] = [angles(x), angles(step)];
      limbs.forEach((limb, k) => limb.steady(moves[k], turns[k]));
      step.splice(cuts[1], width, ...moves.flat());
    };
    const start = [0, 0, 0, 0, 0, 0, ...bent.flat()];
    const { theta: x, residual } = steps(rows, start, toward, bounds, steady);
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

  #freeAxis(world: World, legs: Limb[], free: Held[]): THREE.Vector3 | null {
    const { moves, pivot } = this.#moves(world, legs, free);
    if (!moves.length) return null;
    const turning = decompose(
      moves.map((move) => [move[0], move[1], move[2]]),
      3,
    ).sizes.filter((size) => Math.sqrt(size) > 1e-6);
    if (turning.length < moves.length) return null;
    const A: number[][] = [];
    const b: number[] = [];
    for (const move of moves) {
      const w = new THREE.Vector3(move[0], move[1], move[2]);
      A.push(...rows(crossing(w)).map((row) => row.map((value) => -value)));
      b.push(-move[3], -move[4], -move[5]);
    }
    return new THREE.Vector3(...lstsq(A, b)).add(pivot);
  }

  #moves(world: World, legs: Limb[], free: Held[]) {
    const pivot = world.position[0];
    const J: number[][] = [];
    const block = (turning: M3, moving: M3) => {
      for (let r = 0; r < 3; r++) J.push([...turning.slice(3 * r, 3 * r + 3), ...moving.slice(3 * r, 3 * r + 3)]);
    };
    for (const { anchor, target } of [...legs.flatMap((leg) => leg.held), ...free]) {
      const p = this.at(anchor, world, target);
      p.sub(apply(target.fixes, p.clone().sub(target.point)));
      block(mul(target.fixes, crossing(p.sub(pivot))), target.fixes);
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
    return { moves: v.filter((_, k) => Math.sqrt(sizes[k]) <= cut), pivot };
  }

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
    const share = turns.map((w) => w[0] * axis.x + w[1] * axis.y + w[2] * axis.z);
    const norm = share.reduce((s, x) => s + x * x, 0);
    const slide = new THREE.Vector3();
    moves.forEach((move, k) => slide.add(new THREE.Vector3(move[3], move[4], move[5]).multiplyScalar(share[k] / norm)));
    for (const [k, move] of moves.entries()) {
      const other = new THREE.Vector3(move[3], move[4], move[5]).addScaledVector(slide, -share[k]);
      if (other.addScaledVector(axis, -other.dot(axis)).length() > 1e-6) {
        throw new Error("plumb: its holds leave the figure free to slide across the axis of its turn");
      }
    }
    const across = slide.addScaledVector(axis, -slide.dot(axis));
    return { point: axis.clone().cross(across).add(pivot), axis };
  }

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
    const arm = world.position[0].clone().sub(point);
    const shift = arm.clone().applyQuaternion(spin).sub(arm);
    const out: Placement = {
      turn: spin.clone().multiply(placed.turn),
      root: [placed.root[0] + shift.x, placed.root[1] + shift.y, placed.root[2] + shift.z],
    };
    if (placed.rotations) out.rotations = placed.rotations.map((r, j) => (j ? r : spin.clone().multiply(r)));
    return { placed: out, angle };
  }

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

  #lowest(anchor: string, world: World, direction: THREE.Vector3): THREE.Vector3 {
    if (!this.#surface) throw new Error(`anchor ${anchor} rests with its surface, and no surface was given`);
    let low = Infinity;
    const near: { along: number; point: THREE.Vector3 }[] = [];
    posed(this.#surface(anchor), this.rig, world, (_, x, y, z) => {
      const along = x * direction.x + y * direction.y + z * direction.z;
      if (along >= low + TOGETHER) return;
      near.push({ along, point: new THREE.Vector3(x, y, z) });
      low = Math.min(low, along);
    });
    const at = new THREE.Vector3();
    let whole = 0;
    for (const { along, point } of near) {
      const share = Math.max(1 - (along - low) / TOGETHER, 0) ** 2;
      whole += share;
      at.addScaledVector(point, share);
    }
    at.divideScalar(whole);
    return at.addScaledVector(direction, low - at.dot(direction));
  }
}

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

export function nearPlane(
  skin: Skin,
  rig: Rig,
  world: World,
  direction: THREE.Vector3,
  margin: number,
  over: (x: number, z: number) => boolean = () => true,
): Skin {
  const along: number[] = [];
  let low = Infinity;
  posed(skin, rig, world, (i, x, y, z) => {
    along[i] = over(x, z) ? x * direction.x + y * direction.y + z * direction.z : Infinity;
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

function posed(skin: Skin, rig: Rig, world: World, visit: (i: number, x: number, y: number, z: number) => void) {
  const { positions, joints, weights } = skin;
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

function felt(facing: THREE.Quaternion, turn: number[], least: number) {
  const own = new THREE.Vector3(turn[0], turn[1], turn[2]).applyQuaternion(facing.clone().invert());
  if (Math.abs(own.x) < least) own.x = 0;
  if (Math.abs(own.y) < least) own.y = 0;
  if (Math.abs(own.z) < least) own.z = 0;
  return own.applyQuaternion(facing);
}
