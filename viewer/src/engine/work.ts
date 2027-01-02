import * as THREE from "three";
import { cross, dot, plus, times } from "./algebra";
import { Fibres } from "./fibres";
import type { Held } from "./holds";
import type { Meta, PropSpec, Vec3, WorkSpec } from "./meta";
import type { Pulls, Turn } from "./pulls";
import type { Rig } from "./rig";
import { tension, twist } from "./tissue";

type World = ReturnType<Rig["world"]>;
type Side = "r" | "l";

export interface Load {
  at: { joint: string; offset: Vec3 }[];
  mass?: number;
  force?: Vec3;
}

export interface Support {
  held?: Held[];
  props?: PropSpec[];
  stands?: boolean;
  loads?: Load[];
}

export interface Worked {
  work: Record<string, number>;
  falls: boolean;
  needs: number;
  flies: boolean;
}

const SIDES = ["r", "l"] as const;
const GRAVITY = 9.81;
const LOAD = 100;
const FALLS = 0.08;
const ENDLESS = 1e6;
const HUNG = 0.1;
const SMALL = 0.01;
const EQUALLY_LOW = 1e-6;
const NEARBY = 8;
const FINGERS = ["thumb", "index", "middle", "ring", "little"];
const UP: Vec3 = [0, 1, 0];

const unit = (a: Vec3): Vec3 => times(a, 1 / Math.hypot(...a));

interface Touch {
  joint: number;
  point: Vec3;
  direction: Vec3;
  cost: number;
  grip: number;
  most: number;
  load?: number;
}

const MOMENT_NOT_FORCE = -1;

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

  cut(columns: number) {
    this.starts.length = columns + 1;
    this.rows.length = this.values.length = this.starts[columns];
    this.costs.length = this.most.length = columns;
  }
}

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
    if (!way) break;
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

function solveSymmetric(M: Float64Array, b: Float64Array): Float64Array | null {
  const n = b.length;
  const x = Float64Array.from(b);
  for (let r = 0; r < n; r++) {
    const row = r * n;
    for (let c = 0; c <= r; c++) {
      const other = c * n;
      let sum = M[row + c];
      for (let k = 0; k < c; k++) sum -= M[row + k] * M[other + k];
      if (c === r && !(sum > 0)) return null;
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

function across(normal: Vec3): [Vec3, Vec3] {
  const one = unit(cross(normal, Math.abs(normal[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
  return [one, cross(normal, one)];
}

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

interface Lean {
  way: Vec3;
  cost: number;
  most?: number;
}

function leansOf({ socket, costs }: WorkSpec): Lean[] {
  const { out, up, rim } = socket;
  const front = cross(up, out);
  const rays = Array.from({ length: 8 }, (_, k): Lean => {
    const [rise, ahead] = [Math.cos((k * Math.PI) / 4), Math.sin((k * Math.PI) / 4)];
    const upward = plus(out, up, rise * (rise > 0 ? rim.up : rim.down));
    return { way: plus(upward, front, ahead * (ahead > 0 ? rim.front : rim.back)), cost: costs.bone };
  });
  const ways = [times(out, -1), up, times(up, -1), front, times(front, -1)];
  return [...rays, ...ways.map((way) => ({ way, cost: costs.ligament, most: socket.capsule / LOAD }))];
}

interface Spot {
  joint: number;
  offset: Vec3;
}

export class Work {
  readonly #rig: Rig;
  readonly #pulls: Pulls;
  readonly #table: WorkSpec;
  readonly #turns: (Turn & { below: Uint8Array })[];
  readonly #at: Map<string, number>;
  readonly #reserve: Float64Array;
  readonly points: Spot[] = [];
  readonly #weights: number[] = [];
  readonly #skin: Spot[] = [];
  readonly #fingers: Uint8Array;
  readonly #hands: Record<Side, number>;
  readonly #tip: Vec3;
  readonly #socket: Lean[];
  readonly #fibres: Fibres;
  readonly #shares: number[];
  #before: [Float64Array, Float64Array] | null = null;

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
    this.#socket = leansOf(table);
    this.#fibres = new Fibres(table, pulls.lines);
    const whole = new Map<string, number>();
    for (const { muscle, side, newtons } of pulls.lines)
      if (side === "r") whole.set(muscle, (whole.get(muscle) ?? 0) + newtons);
    this.#shares = pulls.lines.map(({ muscle, newtons }) => newtons / whole.get(muscle)!);
  }

  get none(): Worked {
    return { work: this.#byMuscle(new Float64Array(this.#shares.length)), falls: false, needs: 0, flies: true };
  }

  masses(world: World, loads: Load[] = []): Vec3[] {
    const middle = ({ at }: Load) =>
      at.reduce((sum, place) => plus(sum, placed(this.#spot(place), world), 1 / at.length), [0, 0, 0] as Vec3);
    return [...this.points.map((spot) => placed(spot, world)), ...loads.map(middle)];
  }

  lengths(world: World): Float64Array {
    return this.#pulls.lengths(world);
  }

  of(q: THREE.Quaternion[], world: World, on: Support = {}, speeding?: Vec3[], pace?: Float64Array): Worked {
    const { loads = [] } = on;
    const ground = this.#contacts(world, on);
    if (!ground.length) return this.none;
    const touches = [...ground, ...this.#grips(world, loads)];
    const turns = this.#turns;
    const axes = this.#pulls.axes(world);
    const axis = turns.map((_, i) => [...axes.axis.subarray(3 * i, 3 * i + 3)] as Vec3);
    const centre = turns.map((_, i) => [...axes.at.subarray(3 * i, 3 * i + 3)] as Vec3);
    const push = (i: number, point: Vec3, force: Vec3) =>
      turns[i].kind === "slide" ? dot(force, axis[i]) : dot(cross(plus(point, centre[i], -1), force), axis[i]);

    const masses = this.masses(world, loads);
    const weights = [...this.#weights, ...loads.map(({ mass = 0 }) => mass)];
    const falling = masses.map((_, k): Vec3 => {
      const [x, y, z] = speeding?.[k] ?? [0, 0, 0];
      return times([-x, -GRAVITY - y, -z], weights[k]);
    });
    const [hung, middles] = [falling, masses].map((all) => all.slice(this.points.length));
    const rowsOf = (load: number) => turns.length + 6 * load;
    const asked = new Float64Array(rowsOf(loads.length));
    loads.forEach(({ force = [0, 0, 0] }, k) => asked.set(plus(hung[k], force), rowsOf(k)));
    const reserve = new Float64Array(asked.length).fill(HUNG);
    reserve.set(this.#reserve);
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

    const lines = this.#shares.length;
    const { arms, lengths } = this.#pulls.pulling(world, axes);
    const newtons = this.#fibres.force(lengths, pace);
    const columns = new Columns();
    for (let k = 0; k < lines; k++) {
      turns.forEach((_, i) => columns.put(i, arms[i * lines + k] * newtons[k]));
      columns.end(this.#table.volumes[k >> 1]);
    }
    for (const { joint, point, direction, cost, grip, most, load } of touches) {
      turns.forEach(({ kind, side, below }, i) => {
        if (kind === "fingers" ? grip !== 1 + SIDES.indexOf(side as Side) : !below[joint]) return;
        if (grip !== MOMENT_NOT_FORCE) columns.put(i, LOAD * push(i, point, direction));
        else if (kind !== "slide") columns.put(i, dot(direction, axis[i]));
      });
      if (load !== undefined) {
        const turning = grip === MOMENT_NOT_FORCE;
        const force = times(direction, turning ? 0 : LOAD);
        const moment = turning ? direction : cross(plus(point, middles[load], -1), force);
        [...force, ...moment].forEach((value, i) => columns.put(rowsOf(load) + i, value));
      }
      columns.end(cost, most);
    }
    this.#supports(columns, q, world, push);
    this.#tissue(columns, q);

    const before = this.#before?.[0].length === asked.length ? this.#before : null;
    const first = shareLoad(columns, asked, reserve, lines, before?.[0]);
    const [held, loose] = [columns.costs.length, new Float64Array(asked.length)];
    turns.forEach(({ part, kind, below }, i) => {
      if (kind === "slide" || kind === "fingers" || part === "body") return;
      let load = carried[i];
      touches.forEach(({ joint, grip, direction }, k) => {
        if (grip !== MOMENT_NOT_FORCE && below[joint]) load = plus(load, direction, LOAD * first.x[lines + k]);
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
      return shareLoad(columns, asked, reserve, lines, from, steps);
    };
    let found = before && share(slack, before[1], NEARBY);
    if (!found?.done) {
      const { multipliers } = share(10 * slack, first.multipliers);
      const from = multipliers.map((m, i) => (Math.abs(m) < 10 * slack * loose[i] ? m / 10 : m));
      found = share(slack, from);
    }
    const solved: [Float64Array, Float64Array] = [first.multipliers, found.multipliers];
    this.#before = solved.every((own) => own.every(Number.isFinite)) ? solved : null;

    const most = FALLS * GRAVITY * this.#table.weight;
    const [force, moment] = [found.residual.subarray(0, 3), found.residual.subarray(3, 6)];
    const falls = !(Math.hypot(...force) <= most && Math.hypot(...moment) <= most);
    let [sum, counts] = [0, 1e-9];
    for (let k = 0; k < lines; k++) {
      const count = this.#table.volumes[k >> 1] * found.x[k] * (found.x[k] + SMALL);
      [sum, counts] = [sum + count * found.x[k], counts + count];
    }
    return { work: this.#byMuscle(found.x), falls, needs: sum / counts, flies: false };
  }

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

  #contacts(world: World, { held = [], props = [], stands = false }: Support): Touch[] {
    const skin = this.#skin.map((spot) => placed(spot, world));
    const out = this.#floor(skin, held, stands ? Math.min(...skin.map((p) => p[1])) : 0);
    for (const hold of held) {
      const prop = props.find((p) => p.id === hold.target.prop);
      if (!prop) continue;
      const { joint, offset, facing } = hold.anchor;
      const bar = () => this.#bar(world, { joint: joint!, offset: offset.toArray() }, prop, facing?.toArray());
      out.push(...(prop.kind === "box" ? this.#box(skin, world, hold) : bar()));
    }
    return out;
  }

  #grips(world: World, loads: Load[]): Touch[] {
    return loads.flatMap(({ at }, load) =>
      at.flatMap((place) => this.#bar(world, this.#spot(place)).map((touch) => ({ ...touch, load }))),
    );
  }

  #spot({ joint, offset }: Load["at"][number]): Spot {
    return { joint: this.#rig.index.get(joint)!, offset };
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
      const lowest = Math.min(...own.map(off));
      const low = own.filter((k) => off(k) < lowest + EQUALLY_LOW).map((k) => skin[k]);
      const point = times(
        low.reduce((a, b) => plus(a, b)),
        1 / low.length,
      );
      out.unshift({ joint: top, point, direction: UP, cost: costs.straight, grip: 0, most: head / LOAD });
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
    if (!mine.length) return [];
    const nearest = mine.reduce((a, b) => (Math.abs(off(b)) < Math.abs(off(a)) ? b : a));
    return this.#pushed(this.#rig.index.get("pelvis")!, skin[nearest], normal);
  }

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
        const close = THREE.MathUtils.clamp(2 - (2 * off(own[i])) / this.#table.touch, 0.1, 1);
        return this.#pushed(joint, skin[own[i]], normal, grip, close);
      });
    });
  }

  #pushed(joint: number, point: Vec3, normal: Vec3, grip = 0, close = 1): Touch[] {
    const { costs, friction } = this.#table;
    const [one, other] = across(normal);
    const leaning = [one, times(one, -1), other, times(other, -1)].map((way) => plus(normal, way, friction));
    return [normal, ...leaning].map((direction, k) => {
      const cost = (k ? costs.leaning : costs.straight) / close ** 2;
      return { joint, point, direction, cost, grip, most: ENDLESS };
    });
  }

  #bar(world: World, spot: Spot, prop?: PropSpec, facing?: Vec3): Touch[] {
    const { along: slide, costs, turn } = this.#table;
    const point = placed(spot, world);
    const touch = (joint: number, at: Vec3, direction: Vec3, grip = 0): Touch => {
      return { joint, point: at, direction, cost: costs.bar, grip, most: ENDLESS };
    };
    const k = SIDES.findIndex((side, i) => spot.joint === this.#hands[side] || this.#fingers[spot.joint] === i + 1);
    const axis = prop?.kind === "cylinder" && (["x", "y", "z"].map((a) => +(a === prop.axis)) as Vec3);
    if (k < 0 && axis) {
      const skin = facing ? placed({ ...spot, offset: facing }, world) : point;
      const away = plus(world.position[spot.joint].toArray(), skin, -1);
      const along = times(axis, dot(away, axis));
      const onItsEnd = dot(along, along) > dot(away, away) / 2;
      return this.#pushed(spot.joint, point, unit(onItsEnd ? along : plus(away, along, -1)));
    }
    if (k < 0) {
      const ways: Vec3[] = [[1, 0, 0], UP, [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]];
      return ways.map((way) => touch(spot.joint, point, way));
    }
    const hand = this.#hands[SIDES[k]];
    const wrist = world.position[hand].toArray();
    let middle: Vec3 = [0, 0, 0];
    for (const finger of FINGERS.slice(1))
      middle = plus(middle, world.position[this.#rig.index.get(`${finger}_01_${SIDES[k]}`)!].toArray(), 1 / 4);
    const fingers = unit(plus(middle, wrist, -1));
    const flexion = this.#rig.joints[hand].dof.find(([name]) => name === "flexion")![1];
    const palm = unit(cross(flexion.clone().applyQuaternion(world.rotation[hand]).toArray(), fingers));
    const back = dot(palm, plus(wrist, point, -1)) > 0 ? palm : times(palm, -1);
    if (prop?.kind === "ring") {
      const pull = unit(plus(prop.at, point, -1));
      const byFingers = (dot(pull, fingers) > 0 || dot(pull, back) < 0) && dot(pull, back) < 0.5;
      return [touch(hand, point, pull, byFingers ? k + 1 : 0)];
    }
    const knuckle = this.#rig.joints[this.#rig.index.get(`middle_01_${SIDES[k]}`)!];
    const bend = knuckle.dof.find(([name]) => name === "flexion")![1];
    const opening = cross(plus(point, middle, -1), bend.clone().applyQuaternion(world.rotation[hand]).toArray());
    const width = cross(fingers, back);
    const line = axis || width;
    const along = times(line, dot(line, width) < 0 ? -1 : 1);
    const open = unit(cross(back, along));
    const rest = cross(along, open);
    const out: Touch[] = [];
    for (const beside of [-0.03, 0.03]) {
      for (let way = 0; way < 8; way++) {
        const base = plus(times(open, Math.cos((way * Math.PI) / 4)), times(rest, Math.sin((way * Math.PI) / 4)));
        const pulls = dot(base, opening) > 0;
        for (const sign of [1, -1]) {
          const direction = plus(base, along, sign * (pulls ? slide.fingers : slide.palm));
          out.push(touch(hand, plus(point, along, beside), direction, pulls ? k + 1 : 0));
        }
      }
    }
    for (const sign of [1, -1])
      out.push({
        joint: hand,
        point,
        direction: times(along, sign),
        cost: costs.turn,
        grip: MOMENT_NOT_FORCE,
        most: turn,
      });
    return out;
  }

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
      const lean = (point: Vec3, force: Vec3, cost: number, most?: number) => {
        this.#turns.forEach((turn, i) => {
          if (turn.part === "blade" && turn.side === side) columns.put(i, LOAD * push(i, point, force));
        });
        columns.end(cost, most);
      };
      const tip = at(this.#tip);
      const strut = unit(plus(tip, world.position[index.get(`clavicle_${side}`)!].toArray(), -1));
      lean(tip, strut, costs.bone);
      lean(tip, times(strut, -1), costs.ligament);
      const trunk = new THREE.Vector3(...UP).applyQuaternion(world.rotation[index.get("spine_05")!]).toArray();
      const raised = THREE.MathUtils.radToDeg(Math.asin(THREE.MathUtils.clamp(dot(trunk, strut), -1, 1)));
      const rise = unit(plus(trunk, strut, -dot(trunk, strut)));
      collarbone.forEach((stop, k) =>
        lean(tip, times(rise, (k ? -1 : 1) * stopped(stop, raised)), costs.bone, stop.most / LOAD),
      );
      const upward = mirrored(axisOf(index.get("scapula_r")!, "upward").toArray());
      const out = new THREE.Vector3(...upward).applyQuaternion(world.rotation[blade]).toArray();
      for (const rib of ribs) lean(at(rib), out, costs.bone);
      const slips = this.#at.get(`shoulder ${side} slide x`)!;
      for (const { way, cost, most } of this.#socket) {
        mirrored(way).forEach((along, k) => columns.put(slips + k, LOAD * along));
        columns.end(cost, most);
      }
      for (const stop of stops) {
        const joint = index.get(`${stop.joint}_${side}`)!;
        const angle = twist(q[joint], axisOf(joint, "flexion").toArray());
        columns.put(this.#at.get(`${stop.part} ${side} flexion`)!, stop.torque * stopped(stop, angle));
        columns.end(costs.bone, (stop.most ?? ENDLESS) / stop.torque);
      }
    }
  }

  #tissue(columns: Columns, q: THREE.Quaternion[]) {
    const { index, joints } = this.#rig;
    for (const own of this.#table.tissue)
      for (const side of this.#at.has(`${own.part} r ${own.what}`) ? SIDES : [""]) {
        const angle = (name: string) => {
          const [bone, rotation] = name.split(".");
          const joint = index.get(side ? `${bone}_${side}` : bone)!;
          return twist(q[joint], joints[joint].dof.find(([dof]) => dof === rotation)![1].toArray());
        };
        columns.put(this.#at.get(`${own.part} ${side} ${own.what}`)!, tension(own, angle));
        columns.end(this.#table.costs.bone, 1);
      }
  }
}

const stopped = ({ free, held }: { free: number; held: number }, angle: number) =>
  THREE.MathUtils.clamp((free - angle) / (free - held), 0, 1);

const _v = new THREE.Vector3();

function placed({ joint, offset }: Spot, world: World): Vec3 {
  return _v
    .set(...offset)
    .applyQuaternion(world.rotation[joint])
    .add(world.position[joint])
    .toArray();
}

const FPS = 30;
const MOMENTS = 8;
const STEP = 3;
const SMOOTH = 2;
const SIGMA = 0.1 * FPS;
const REACH = 4 * SIGMA;
const FALLEN = (0.5 * FPS) / STEP;
const BELL = Array.from({ length: 2 * REACH + 1 }, (_, i) => Math.exp(-((i - REACH) ** 2) / (2 * SIGMA ** 2)));

export interface Reel {
  last: number;
  loop: boolean;
  posed(frame: number): { q: THREE.Quaternion[]; world: World };
  support(frame: number, world: World): Support | null;
  loads?(frame: number, world: World): Load[];
}

export class Course {
  readonly #work: Work;
  readonly #reel: Reel;
  readonly #masses = new Map<number, Vec3[]>();
  readonly #rates = new Map<number, Vec3[]>();
  readonly #lengths = new Map<number, Float64Array>();
  readonly #moments = new Map<number, Worked>();
  #whole: Worked | null = null;

  constructor(work: Work, reel: Reel) {
    this.#work = work;
    this.#reel = reel;
  }

  at(time: number): Worked {
    const { last } = this.#reel;
    const at = THREE.MathUtils.clamp((time * FPS) / STEP, 0, last / STEP);
    const [before, after] = [Math.floor(at) * STEP, Math.min(Math.floor(at + 1) * STEP, last)];
    const share = after > before ? Math.min((at * STEP - before) / (after - before), 1) : 0;
    const now = this.moment(before);
    return share ? between(now, this.moment(after), share) : now;
  }

  get whole(): Worked {
    if (!this.#whole) {
      const { last } = this.#reel;
      const frames = Array.from({ length: MOMENTS }, (_, i) =>
        Math.min(Math.round((last * i) / MOMENTS / STEP) * STEP, last),
      );
      const moments = [...new Set(frames)].map((frame) => this.moment(frame));
      const work: Record<string, number> = {};
      for (const moment of moments)
        for (const [id, t] of Object.entries(moment.work)) work[id] = Math.max(work[id] ?? 0, t);
      const needs = Math.max(...moments.map((m) => m.needs));
      const falls = frames.some((frame) => this.#fallsAround(frame) >= FALLEN);
      this.#whole = { work, falls, needs, flies: moments.every((m) => m.flies) };
    }
    return this.#whole;
  }

  #fallsAround(frame: number): number {
    const falling = (by: number): number => {
      const next = frame + by * STEP;
      const there = Math.abs(by) < FALLEN && next >= 0 && next <= this.#reel.last && this.moment(next).falls;
      return there ? 1 + falling(by + Math.sign(by)) : 0;
    };
    return this.moment(frame).falls ? 1 + falling(1) + falling(-1) : 0;
  }

  moment(frame: number): Worked {
    let found = this.#moments.get(frame);
    if (!found) {
      const { q, world } = this.#reel.posed(frame);
      const [support, loads] = [this.#reel.support(frame, world), this.#reel.loads?.(frame, world)];
      found = support
        ? this.#work.of(q, world, { ...support, loads }, this.#speeding(frame), this.#pace(frame))
        : this.#work.none;
      this.#moments.set(frame, found);
    }
    return found;
  }

  #speeding(frame: number): Vec3[] {
    const sum = BELL.reduce((a, b) => a + b);
    return mean(
      BELL.map((_, i) => this.#rate(this.#frame(frame + i - REACH))),
      BELL.map((share) => share / sum),
    );
  }

  #pace(frame: number): Float64Array {
    const [ahead, behind] = [STEP, -STEP].map((by) => this.#long(this.#frame(frame + by)));
    return ahead.map((length, k) => ((length - behind[k]) * FPS) / (2 * STEP));
  }

  #long(frame: number): Float64Array {
    let found = this.#lengths.get(frame);
    if (!found) this.#lengths.set(frame, (found = this.#work.lengths(this.#reel.posed(frame).world)));
    return found;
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
    if (!found) {
      const { world } = this.#reel.posed(frame);
      this.#masses.set(frame, (found = this.#work.masses(world, this.#reel.loads?.(frame, world))));
    }
    return found;
  }
}

function mean(lists: Vec3[][], shares: number[]): Vec3[] {
  return lists[0].map((_, k) => lists.reduce((sum, list, i) => plus(sum, list[k], shares[i]), [0, 0, 0] as Vec3));
}

export function between(one: Worked, other: Worked, share: number): Worked {
  const work = Object.fromEntries(
    Object.entries(one.work).map(([id, t]) => [id, t + ((other.work[id] ?? 0) - t) * share]),
  );
  return { ...(share < 0.5 ? one : other), work };
}
