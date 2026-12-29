// How hard each muscle works in a posed figure, as a share of what it can do: a port of pipeline/work.py, which says how
// it is found, with the numbers of the metadata (`work`, `masses`; the lines of pull in engine/pulls.ts), checked against
// it (build/verify/work.json).
import * as THREE from "three";
import { cross, dot, plus, times } from "./algebra";
import type { Held } from "./holds";
import type { Meta, PropSpec, Vec3, WorkSpec } from "./meta";
import type { Pulls, Turn } from "./pulls";
import type { Rig } from "./rig";

type World = ReturnType<Rig["world"]>;
type Side = "r" | "l";

/** What holds a posed figure besides the floor: its places on the `props` of its equipment. */
export interface Support {
  held?: Held[];
  props?: PropSpec[];
  /** A still pose that nothing holds: it stands on its lowest point, wherever that is. */
  stands?: boolean;
}

/** What works in a posed figure: by structure id the share of what it can do, over 1 where it takes more than that. */
export interface Worked {
  work: Record<string, number>;
  /** The body lies too far off what holds it to stay there. */
  falls: boolean;
  /** How many times as strong one has to be at least, however the muscles share the load. */
  needs: number;
  /** Nothing holds it. */
  flies: boolean;
}

const SIDES = ["r", "l"] as const;
const GRAVITY = 9.81;
const LOAD = 100; // newtons: what a contact or a support pushes with at 1
const FALLS = 0.08; // metres
const ENDLESS = 1e6;
const SMALL = 0.01; // of its work: below it a muscle costs its square, or many at rest take turns without end
const NEARBY = 8; // steps in which a pose like the one before is found from it
const FINGERS = ["thumb", "index", "middle", "ring", "little"];
const UP: Vec3 = [0, 1, 0];

const unit = (a: Vec3): Vec3 => times(a, 1 / Math.hypot(...a));

/** A way in which something may push the body, as `Touch` of pipeline/work.py. */
interface Touch {
  joint: number;
  point: Vec3;
  direction: Vec3;
  cost: number;
  /** 1 or 2 where the right or left fingers carry it, -1 a moment about the direction instead. */
  grip: number;
  most: number;
}

/** What may hold the body, a column each: what it puts on some turns, what it costs and how much of it there is. */
export class Columns {
  readonly starts = [0];
  readonly rows: number[] = [];
  readonly values: number[] = [];
  readonly costs: number[] = [];
  readonly most: number[] = [];

  put(row: number, value: number) {
    if (!value) return;
    this.rows.push(row);
    this.values.push(value);
  }

  end(cost: number, most = ENDLESS) {
    this.starts.push(this.rows.length);
    this.costs.push(cost);
    this.most.push(most);
  }

  /** The columns up to one, to go on from there. */
  cut(columns: number) {
    this.starts.length = columns + 1;
    this.rows.length = this.values.length = this.starts[columns];
    this.costs.length = this.most.length = columns;
  }
}

/**
 * The least costly way to share a load: x from 0 to `most` with A x + r = b, where a muscle, one of the first `muscles`
 * columns, costs a third of its cube and little more, another column half of its square, and what is left over half of
 * (r / reserve)².
 * Newton on the multipliers, from those of a load nearby where there are any, in at most so many `steps`.
 */
export function shareLoad(
  A: Columns,
  b: Float64Array,
  reserve: Float64Array,
  muscles: number,
  from?: Float64Array,
  steps = 60,
) {
  const [turns, columns] = [b.length, A.costs.length];
  const [starts, rows, values] = [Int32Array.from(A.starts), Int32Array.from(A.rows), Float64Array.from(A.values)];
  const give = reserve.map((r) => r * r);
  const matrix = new Float64Array(turns * turns);

  const at = (multipliers: Float64Array) => {
    const [x, slope, left] = [new Float64Array(columns), new Float64Array(columns), Float64Array.from(b)];
    let value = 0;
    for (let i = 0; i < turns; i++) {
      value += multipliers[i] * (b[i] - (give[i] * multipliers[i]) / 2);
      left[i] -= give[i] * multipliers[i];
    }
    for (let k = 0; k < columns; k++) {
      let gain = 0;
      for (let e = starts[k]; e < starts[k + 1]; e++) gain += values[e] * multipliers[rows[e]];
      if (gain <= 0) continue;
      const [cost, cubed] = [A.costs[k], k < muscles];
      const free = cubed ? (Math.sqrt(SMALL * SMALL + (4 * gain) / cost) - SMALL) / 2 : gain / cost;
      x[k] = Math.min(free, A.most[k]);
      if (free < A.most[k]) slope[k] = 1 / (cost * (cubed ? 2 * free + SMALL : 1));
      value -= gain * x[k] - cost * x[k] ** 2 * (cubed ? x[k] / 3 + SMALL / 2 : 1 / 2);
      for (let e = starts[k]; e < starts[k + 1]; e++) left[rows[e]] -= values[e] * x[k];
    }
    return { multipliers, x, slope, left, value };
  };

  let now = at(from ? Float64Array.from(from) : new Float64Array(turns));
  const done = () => now.left.every((g, i) => Math.abs(g) <= 1e-4 * reserve[i]);
  for (let step = 0; step < steps && !done(); step++) {
    matrix.fill(0);
    for (let i = 0; i < turns; i++) matrix[i * turns + i] = give[i] + 1e-9;
    for (let k = 0; k < columns; k++) {
      if (!now.slope[k]) continue;
      for (let e = starts[k]; e < starts[k + 1]; e++) {
        const [row, by] = [rows[e] * turns, now.slope[k] * values[e]];
        for (let f = starts[k]; f <= e; f++) matrix[row + rows[f]] += by * values[f];
      }
    }
    const way = solveSymmetric(matrix, now.left);
    let rise = 0;
    for (let i = 0; i < turns; i++) rise += now.left[i] * way[i];
    let next = now;
    for (let t = 1; t > 1e-6; t /= 2) {
      next = at(now.multipliers.map((m, i) => m + t * way[i]));
      if (next.value >= now.value + 1e-4 * t * rise) break;
    }
    now = next;
  }
  const residual = now.multipliers.map((m, i) => m * give[i]);
  return { x: now.x, multipliers: now.multipliers, residual, done: done() };
}

/** Solve M x = b for a symmetric positive M given by its lower half, row by row, which it takes apart (Cholesky). */
function solveSymmetric(M: Float64Array, b: Float64Array): Float64Array {
  const n = b.length;
  const x = Float64Array.from(b);
  for (let r = 0; r < n; r++) {
    const row = r * n;
    for (let c = 0; c <= r; c++) {
      const other = c * n;
      let sum = M[row + c];
      for (let k = 0; k < c; k++) sum -= M[row + k] * M[other + k];
      M[row + c] = c < r ? sum / M[other + c] : Math.sqrt(sum);
    }
    for (let k = 0; k < r; k++) x[r] -= M[row + k] * x[k];
    x[r] /= M[row + r];
  }
  for (let r = n - 1; r >= 0; r--) {
    for (let k = r + 1; k < n; k++) x[r] -= M[k * n + r] * x[k];
    x[r] /= M[r * n + r];
  }
  return x;
}

/** Two unit directions square to a surface's normal and to each other. */
function across(normal: Vec3): [Vec3, Vec3] {
  const one = unit(cross(normal, Math.abs(normal[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
  return [one, cross(normal, one)];
}

/**
 * Those of some points that stick out farthest along a surface with this normal, by ways to either side of the middle of
 * a body: along it two points that mirror each other are level, and rounding would choose one.
 */
function rim(points: Vec3[], normal: Vec3): number[] {
  const [one, other] = across(normal);
  const found = new Set<number>();
  for (let way = 0; way < 6; way++) {
    const turn = ((way + 0.5) * Math.PI) / 3;
    const out = plus(times(one, Math.cos(turn)), times(other, Math.sin(turn)));
    let best = 0;
    points.forEach((p, k) => dot(p, out) > dot(points[best], out) + 1e-12 && (best = k));
    found.add(best);
  }
  return [...found];
}

/** The degrees that a rotation turns about an axis. */
function twist(q: THREE.Quaternion, [x, y, z]: Vec3): number {
  const angle = 2 * Math.atan2(q.x * x + q.y * y + q.z * z, q.w);
  return THREE.MathUtils.radToDeg(THREE.MathUtils.euclideanModulo(angle + Math.PI, 2 * Math.PI) - Math.PI);
}

/** A point of the body: its joint, its offset from that at rest. */
interface Spot {
  joint: number;
  offset: Vec3;
}

export class Work {
  readonly #rig: Rig;
  readonly #pulls: Pulls;
  readonly #table: WorkSpec;
  readonly #turns: (Turn & { below: Uint8Array })[]; // each with the joints that move with it
  readonly #at: Map<string, number>;
  readonly #reserve: Float64Array;
  /** The mass of the body as points, each segment two, in the order of `masses` one after the other. */
  readonly points: Spot[] = [];
  readonly #weights: number[] = []; // of the points, in kilograms
  readonly #skin: Spot[] = [];
  readonly #fingers: Uint8Array; // by joint: 1 for the right hand's, 2 for the left's
  readonly #hands: Record<Side, number>;
  readonly #tip: Vec3; // of the right blade, where the collarbone meets it, from the blade's joint
  readonly #newtons: Float64Array;
  readonly #shares: number[]; // of each line in its muscle
  #before: [Float64Array, Float64Array] | null = null; // the multipliers of the pose before

  constructor(meta: Meta, rig: Rig, pulls: Pulls) {
    this.#rig = rig;
    this.#pulls = pulls;
    const table = (this.#table = meta.work!);
    const joint = (name: string) => rig.index.get(name)!;
    const below = (top: number) => {
      const out = new Uint8Array(rig.joints.length);
      for (const { index, parent } of rig.joints) out[index] = +(index === top || (parent >= 0 && !!out[parent]));
      return out;
    };
    this.#turns = pulls.turns.map((turn) => ({ ...turn, below: below(turn.joint) }));
    this.#at = new Map(this.#turns.map(({ part, side, what }, i) => [`${part} ${side} ${what}`, i]));
    this.#reserve = Float64Array.from(this.#turns, (t) => t.reserve);
    for (const sign of [1, -1]) {
      for (const m of meta.masses!) {
        this.points.push({ joint: joint(m.joint), offset: plus(m.offset, m.rod!, sign) });
        this.#weights.push((m.share / 2) * table.weight);
      }
    }
    for (const [name, offsets] of Object.entries(table.skin))
      for (const offset of offsets) this.#skin.push({ joint: joint(name), offset });
    this.#hands = { r: joint("hand_r"), l: joint("hand_l") };
    this.#fingers = new Uint8Array(rig.joints.length);
    SIDES.forEach((side, k) => {
      for (const finger of FINGERS)
        below(joint(`${finger}_01_${side}`)).forEach((on, j) => on && (this.#fingers[j] = k + 1));
    });
    const blade = meta.drivers!.follow!.find((f) => f.of === "scapula")!;
    this.#tip = plus(blade.point, rig.joints[joint("scapula_r")].position.toArray(), -1);
    this.#newtons = Float64Array.from(pulls.lines, (line) => line.newtons * table.strength);
    const whole = new Map<string, number>();
    for (const { muscle, side, newtons } of pulls.lines)
      if (side === "r") whole.set(muscle, (whole.get(muscle) ?? 0) + newtons);
    this.#shares = pulls.lines.map(({ muscle, newtons }) => newtons / whole.get(muscle)!);
  }

  /** Nothing works: the figure is in the air. */
  get none(): Worked {
    return { work: this.#byMuscle(new Float64Array(this.#newtons.length)), falls: false, needs: 0, flies: true };
  }

  /** Where the points of the body's mass are. */
  masses(world: World): Vec3[] {
    return this.points.map((spot) => placed(spot, world));
  }

  /**
   * How hard each muscle works in the pose `q`, with its joints at `world`, on the floor with whatever is there and held
   * as `on` says. `speeding`: the accelerations of `masses` in a movement. A pose near the one before is found faster.
   */
  of(q: THREE.Quaternion[], world: World, on: Support = {}, speeding?: Vec3[]): Worked {
    const touches = this.#contacts(world, on);
    if (!touches.length) return this.none;
    const turns = this.#turns;
    const axes = this.#pulls.axes(world);
    const axis = turns.map((_, i) => [...axes.axis.subarray(3 * i, 3 * i + 3)] as Vec3);
    const centre = turns.map((_, i) => [...axes.at.subarray(3 * i, 3 * i + 3)] as Vec3);
    // what a push puts on a turn
    const push = (i: number, point: Vec3, force: Vec3) =>
      turns[i].kind === "slide" ? dot(force, axis[i]) : dot(cross(plus(point, centre[i], -1), force), axis[i]);

    const masses = this.masses(world);
    const falling = masses.map((_, k): Vec3 => {
      const [x, y, z] = speeding?.[k] ?? [0, 0, 0];
      return times([-x, -GRAVITY - y, -z], this.#weights[k]);
    });
    const asked = new Float64Array(turns.length);
    const carried = turns.map(({ kind, below }, i): Vec3 => {
      let sum: Vec3 = [0, 0, 0];
      if (kind === "fingers") return sum;
      this.points.forEach(({ joint }, k) => {
        if (!below[joint]) return;
        asked[i] -= push(i, masses[k], falling[k]);
        sum = plus(sum, falling[k]);
      });
      return sum;
    });

    const lines = this.#newtons.length;
    const arms = this.#pulls.arms(world, axes);
    const columns = new Columns();
    for (let k = 0; k < lines; k++) {
      turns.forEach((_, i) => columns.put(i, arms[i * lines + k] * this.#newtons[k]));
      columns.end(this.#shares[k]);
    }
    for (const { joint, point, direction, cost, grip, most } of touches) {
      turns.forEach(({ kind, side, below }, i) => {
        if (kind === "fingers" ? grip !== 1 + SIDES.indexOf(side as Side) : !below[joint]) return;
        if (grip >= 0) columns.put(i, LOAD * push(i, point, direction));
        else if (kind !== "slide") columns.put(i, dot(direction, axis[i]));
      });
      columns.end(cost, most);
    }
    this.#supports(columns, q, world, push);

    const first = shareLoad(columns, asked, this.#reserve, lines, this.#before?.[0]);
    // a little of what each joint carries, times the slack, is taken off its turns for nearly nothing
    const [held, loose] = [columns.costs.length, new Float64Array(turns.length)];
    turns.forEach(({ part, kind, below }, i) => {
      if (kind === "slide" || kind === "fingers" || part === "body") return;
      let load = carried[i];
      touches.forEach(({ joint, grip, direction }, k) => {
        if (grip >= 0 && below[joint]) load = plus(load, direction, LOAD * first.x[lines + k]);
      });
      loose[i] = this.#table.slack * Math.hypot(...load) + 1e-6;
      for (const way of [1, -1]) {
        columns.put(i, way);
        columns.end(0, loose[i]);
      }
    });
    const { slack } = this.#table.costs;
    const share = (cost: number, from: Float64Array, steps?: number) => {
      columns.costs.fill(cost, held);
      return shareLoad(columns, asked, this.#reserve, lines, from, steps);
    };
    let found = this.#before && share(slack, this.#before[1], NEARBY);
    if (!found?.done) {
      // so little a cost is met from one of ten times as much: Newton bounces at a bend as sharp
      const { multipliers } = share(10 * slack, first.multipliers);
      const from = multipliers.map((m, i) => (Math.abs(m) < 10 * slack * loose[i] ? m / 10 : m)); // as much slack
      found = share(slack, from);
    }
    this.#before = [first.multipliers, found.multipliers];

    const most = FALLS * GRAVITY * this.#table.weight;
    const [force, moment] = [found.residual.subarray(0, 3), found.residual.subarray(3, 6)];
    const falls = Math.hypot(...force) > most || Math.hypot(...moment) > most;
    let [sum, counts] = [0, 1e-9];
    this.#shares.forEach((part, k) => {
      const count = part * found.x[k] * (found.x[k] + SMALL);
      [sum, counts] = [sum + count * found.x[k], counts + count];
    });
    return { work: this.#byMuscle(found.x), falls, needs: sum / counts, flies: false };
  }

  // The work of every muscle from that of its lines; one without a line of its own has that of those it goes with.
  #byMuscle(x: Float64Array): Record<string, number> {
    const work: Record<string, number> = {};
    this.#pulls.lines.forEach(({ muscle, side }, k) => {
      const id = `${muscle}_${side}`;
      work[id] = (work[id] ?? 0) + x[k] * this.#shares[k];
    });
    for (const [muscle, others] of Object.entries(this.#table.with))
      for (const side of SIDES)
        work[`${muscle}_${side}`] = others.reduce((sum, other) => sum + work[`${other}_${side}`], 0) / others.length;
    return work;
  }

  // ---- what touches

  #contacts(world: World, { held = [], props = [], stands = false }: Support): Touch[] {
    const skin = this.#skin.map((spot) => placed(spot, world));
    const out = this.#floor(skin, held, stands ? Math.min(...skin.map((p) => p[1])) : 0);
    for (const hold of held) {
      const prop = props.find((p) => p.id === hold.target.prop);
      if (prop) out.push(...(prop.kind === "box" ? this.#box(skin, world, hold) : this.#bar(world, hold, prop)));
    }
    return out;
  }

  #floor(skin: Vec3[], held: Held[], floor: number): Touch[] {
    const { touch, costs, head } = this.#table;
    const [on, own] = [[] as number[], [] as number[]];
    const top = this.#rig.index.get("head")!;
    const off = (k: number) => skin[k][1] - floor;
    skin.forEach((_, k) => off(k) < touch && (this.#skin[k].joint === top ? own : on).push(k));
    const rests = held.some(({ anchor, target }) => /^(crown|forehead)/.test(anchor.name) && target.prop === "floor");
    if (rests) return this.#patches(skin, [...on, ...own], off, UP);
    const out = this.#patches(skin, on, off, UP);
    if (own.length) {
      const low = own.reduce((a, b) => (off(b) < off(a) ? b : a));
      const most = head / LOAD;
      out.unshift({ joint: top, point: skin[low], direction: UP, cost: costs.straight, grip: 0, most });
    }
    return out;
  }

  #box(skin: Vec3[], world: World, { anchor, target }: Held): Touch[] {
    const normal = target.direction!.toArray();
    const point = target.point.toArray();
    const own = new Set(anchor.region.length ? anchor.region : [anchor.joint!]);
    const mine = [...skin.keys()].filter((k) => own.has(this.#skin[k].joint));
    const off = (k: number) => dot(plus(skin[k], point, -1), normal);
    const over = (p: Vec3) =>
      !target.half ||
      [0, 1, 2].every((i) => Math.abs(normal[i]) >= 0.5 || Math.abs(p[i] - point[i]) <= target.half![i]);
    const near = mine.filter((k) => Math.abs(off(k)) < this.#table.touch && over(skin[k]));
    if (near.length) return this.#patches(skin, near, off, normal);
    if (anchor.joint !== null)
      return this.#pushed(
        anchor.joint,
        placed({ joint: anchor.joint, offset: anchor.offset.toArray() }, world),
        normal,
      );
    const nearest = mine.reduce((a, b) => (Math.abs(off(b)) < Math.abs(off(a)) ? b : a));
    return this.#pushed(this.#rig.index.get("pelvis")!, skin[nearest], normal);
  }

  // The touches of the skin that is near what has this normal, `off` it by so much: a patch a bone, one for all the
  // fingers of a hand.
  #patches(skin: Vec3[], near: number[], off: (k: number) => number, normal: Vec3): Touch[] {
    const patches = new Map<number, number[]>();
    for (const k of near) {
      const { joint } = this.#skin[k];
      const patch = this.#fingers[joint] ? -this.#fingers[joint] : joint;
      patches.set(patch, [...(patches.get(patch) ?? []), k]);
    }
    return [...patches].flatMap(([patch, own]) => {
      const grip = Math.max(-patch, 0);
      const joint = grip ? this.#hands[SIDES[grip - 1]] : patch;
      return rim(
        own.map((k) => skin[k]),
        normal,
      ).flatMap((i) => {
        // past half the way what comes off the surface carries less and less
        const close = THREE.MathUtils.clamp(2 - (2 * off(own[i])) / this.#table.touch, 0.1, 1);
        return this.#pushed(joint, skin[own[i]], normal, grip, close);
      });
    });
  }

  // The touches of a point of the skin on a surface: straight, or leaning as far as friction lets it.
  #pushed(joint: number, point: Vec3, normal: Vec3, grip = 0, close = 1): Touch[] {
    const { costs, friction } = this.#table;
    const [one, other] = across(normal);
    const leaning = [one, times(one, -1), other, times(other, -1)].map((way) => plus(normal, way, friction));
    return [normal, ...leaning].map((direction, k) => {
      const cost = (k ? costs.leaning : costs.straight) / close ** 2;
      return { joint, point, direction, cost, grip, most: ENDLESS };
    });
  }

  #bar(world: World, { anchor }: Held, prop: PropSpec): Touch[] {
    const { along: slide, costs, turn } = this.#table;
    const point = placed({ joint: anchor.joint!, offset: anchor.offset.toArray() }, world);
    const touch = (joint: number, at: Vec3, direction: Vec3, grip = 0): Touch => {
      return { joint, point: at, direction, cost: costs.bar, grip, most: ENDLESS };
    };
    const k = SIDES.indexOf(anchor.name.at(-1) as Side);
    if (k < 0 || !(anchor.joint === this.#hands[SIDES[k]] || this.#fingers[anchor.joint!] === k + 1)) {
      // held whichever way it pulls
      const ways: Vec3[] = [[1, 0, 0], UP, [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]];
      return ways.map((way) => touch(anchor.joint!, point, way));
    }
    const hand = this.#hands[SIDES[k]];
    const wrist = world.position[hand].toArray();
    let middle: Vec3 = [0, 0, 0];
    for (const finger of FINGERS.slice(1))
      middle = plus(middle, world.position[this.#rig.index.get(`${finger}_01_${SIDES[k]}`)!].toArray(), 1 / 4);
    const fingers = unit(plus(middle, wrist, -1));
    const flexion = this.#rig.joints[hand].dof.find(([name]) => name === "flexion")![1];
    const palm = unit(cross(flexion.clone().applyQuaternion(world.rotation[hand]).toArray(), fingers));
    const back = dot(palm, plus(wrist, point, -1)) > 0 ? palm : times(palm, -1); // from the bar into the palm
    if (prop.kind === "ring") {
      const pull = unit(plus(prop.at, point, -1));
      const byFingers = (dot(pull, fingers) > 0 || dot(pull, back) < 0) && dot(pull, back) < 0.5;
      return [touch(hand, point, pull, byFingers ? k + 1 : 0)];
    }
    const along = cross(fingers, back);
    const out: Touch[] = [];
    // the grip is as wide as the hand; the curled fingers carry what pulls the bar out of the palm
    for (const beside of [-0.03, 0.03]) {
      for (let way = 0; way < 8; way++) {
        const base = plus(times(fingers, Math.cos((way * Math.PI) / 4)), times(back, Math.sin((way * Math.PI) / 4)));
        const pulls = dot(base, plus(fingers, back, -1)) > 0.1;
        for (const sign of [1, -1]) {
          const direction = plus(base, along, sign * (pulls ? slide.fingers : slide.palm));
          out.push(touch(hand, plus(point, along, beside), direction, pulls ? k + 1 : 0));
        }
      }
    }
    // and its friction holds a small turn about the bar
    for (const sign of [1, -1])
      out.push({ joint: hand, point, direction: times(along, sign), cost: costs.turn, grip: -1, most: turn });
    return out;
  }

  // What bone and ligament hold with.
  #supports(
    columns: Columns,
    q: THREE.Quaternion[],
    world: World,
    push: (turn: number, point: Vec3, force: Vec3) => number,
  ) {
    const { ribs, collarbone, stops, costs } = this.#table;
    const { index, joints } = this.#rig;
    const axisOf = (joint: number, name: string) => joints[joint].dof.find(([dof]) => dof === name)![1];
    for (const side of SIDES) {
      const blade = index.get(`scapula_${side}`)!;
      const mirrored = ([x, y, z]: Vec3): Vec3 => [side === "l" ? -x : x, y, z];
      const at = (offset: Vec3) => placed({ joint: blade, offset: mirrored(offset) }, world);
      const lean = (point: Vec3, force: Vec3, cost: number) => {
        this.#turns.forEach((turn, i) => {
          if (turn.part === "blade" && turn.side === side) columns.put(i, LOAD * push(i, point, force));
        });
        columns.end(cost);
      };
      const tip = at(this.#tip);
      const strut = unit(plus(tip, world.position[index.get(`clavicle_${side}`)!].toArray(), -1));
      lean(tip, strut, costs.bone);
      lean(tip, times(strut, -1), costs.ligament);
      const trunk = new THREE.Vector3(...UP).applyQuaternion(world.rotation[index.get("spine_05")!]).toArray();
      const raised = THREE.MathUtils.radToDeg(Math.asin(dot(trunk, strut)));
      const rise = unit(plus(trunk, strut, -dot(trunk, strut)));
      collarbone.forEach((stop, k) => lean(tip, times(rise, (k ? -1 : 1) * stopped(stop, raised)), costs.bone));
      const upward = mirrored(axisOf(index.get("scapula_r")!, "upward").toArray());
      const out = new THREE.Vector3(...upward).applyQuaternion(world.rotation[blade]).toArray();
      for (const rib of ribs) lean(at(rib), out, costs.bone);
      for (const stop of stops) {
        const joint = index.get(`${stop.joint}_${side}`)!;
        const angle = twist(q[joint], axisOf(joint, "flexion").toArray());
        columns.put(this.#at.get(`${stop.part} ${side} flexion`)!, stop.torque * stopped(stop, angle));
        columns.end(costs.bone, (stop.most ?? ENDLESS) / stop.torque);
      }
    }
  }
}

/** How much of a stop's hold there is at an angle: none until `free`, all from `held` on. */
const stopped = ({ free, held }: { free: number; held: number }, angle: number) =>
  THREE.MathUtils.clamp((free - angle) / (free - held), 0, 1);

const _v = new THREE.Vector3();

/** Where a point of the body is in a posed figure. */
function placed({ joint, offset }: Spot, world: World): Vec3 {
  return _v
    .set(...offset)
    .applyQuaternion(world.rotation[joint])
    .add(world.position[joint])
    .toArray();
}

const FPS = 30; // of the frames
const MOMENTS = 8; // of a clip, looked at for what is said of all of it
const STEP = 3; // frames between two moments that are worked out; what lies between is on the line between them
const SMOOTH = 2; // frames each side over which an acceleration is averaged, as in pipeline/balance.py
const SIGMA = 0.1 * FPS; // and of the bell it is smoothed with then
const REACH = 4 * SIGMA;
const BELL = Array.from({ length: 2 * REACH + 1 }, (_, i) => Math.exp(-((i - REACH) ** 2) / (2 * SIGMA ** 2)));

/** A clip as its work is found: its last frame, and its pose and what holds it in a frame, null while it flies. */
export interface Reel {
  last: number;
  loop: boolean;
  posed(frame: number): { q: THREE.Quaternion[]; world: World };
  support(frame: number, world: World): Support | null;
}

/** How hard the muscles work over a clip: each moment is worked out when it is asked for, once. */
export class Course {
  readonly #work: Work;
  readonly #reel: Reel;
  readonly #masses = new Map<number, Vec3[]>();
  readonly #rates = new Map<number, Vec3[]>();
  readonly #moments = new Map<number, Worked>();
  #whole: Worked | null = null;

  constructor(work: Work, reel: Reel) {
    this.#work = work;
    this.#reel = reel;
  }

  /** At a time in seconds. */
  at(time: number): Worked {
    const { last } = this.#reel;
    const at = THREE.MathUtils.clamp((time * FPS) / STEP, 0, last / STEP);
    const [before, after] = [Math.floor(at) * STEP, Math.min(Math.floor(at + 1) * STEP, last)];
    const share = after > before ? Math.min((at * STEP - before) / (after - before), 1) : 0;
    const now = this.moment(before);
    return share ? between(now, this.moment(after), share) : now;
  }

  /** Over all of it: the most of each muscle's work at any of some moments, and of what it needs; whether it falls. */
  get whole(): Worked {
    if (!this.#whole) {
      const { last } = this.#reel;
      const frames = Array.from({ length: MOMENTS }, (_, i) => Math.round((last * i) / MOMENTS / STEP) * STEP);
      const moments = [...new Set(frames)].map((frame) => this.moment(frame));
      const work: Record<string, number> = {};
      for (const moment of moments)
        for (const [id, t] of Object.entries(moment.work)) work[id] = Math.max(work[id] ?? 0, t);
      const needs = Math.max(...moments.map((m) => m.needs));
      this.#whole = { work, falls: moments.some((m) => m.falls), needs, flies: moments.every((m) => m.flies) };
    }
    return this.#whole;
  }

  /** In a frame. */
  moment(frame: number): Worked {
    let found = this.#moments.get(frame);
    if (!found) {
      const { q, world } = this.#reel.posed(frame);
      const support = this.#reel.support(frame, world);
      found = support ? this.#work.of(q, world, support, this.#speeding(frame)) : this.#work.none;
      this.#moments.set(frame, found);
    }
    return found;
  }

  // The accelerations of the masses, smoothed over a tenth of a second as `acceleration` of pipeline/work.py does; those
  // of a loop, whose last frame is its first, round its seam.
  #speeding(frame: number): Vec3[] {
    const sum = BELL.reduce((a, b) => a + b);
    return mean(
      BELL.map((_, i) => this.#rate(this.#frame(frame + i - REACH))),
      BELL.map((share) => share / sum),
    );
  }

  #frame(frame: number): number {
    const { last, loop } = this.#reel;
    return loop && last > 1 ? THREE.MathUtils.euclideanModulo(frame, last) : THREE.MathUtils.clamp(frame, 0, last);
  }

  #rate(frame: number): Vec3[] {
    let found = this.#rates.get(frame);
    if (!found) {
      const at = Array.from({ length: 2 * SMOOTH + 3 }, (_, i) => this.#where(this.#frame(frame + i - SMOOTH - 1)));
      const shares = at.map(() => 0);
      for (let i = 1; i <= 2 * SMOOTH + 1; i++)
        for (const [near, by] of [
          [i - 1, 1],
          [i, -2],
          [i + 1, 1],
        ])
          shares[near] += (by * FPS ** 2) / (2 * SMOOTH + 1);
      this.#rates.set(frame, (found = mean(at, shares)));
    }
    return found;
  }

  #where(frame: number): Vec3[] {
    let found = this.#masses.get(frame);
    if (!found) this.#masses.set(frame, (found = this.#work.masses(this.#reel.posed(frame).world)));
    return found;
  }
}

/** Several lists of vectors as one, each with its share. */
function mean(lists: Vec3[][], shares: number[]): Vec3[] {
  return lists[0].map((_, k) => lists.reduce((sum, list, i) => plus(sum, list[k], shares[i]), [0, 0, 0] as Vec3));
}

/** What works a share of the way from one moment to another. */
export function between(one: Worked, other: Worked, share: number): Worked {
  const work = Object.fromEntries(
    Object.entries(one.work).map(([id, t]) => [id, t + ((other.work[id] ?? 0) - t) * share]),
  );
  return { ...(share < 0.5 ? one : other), work };
}
