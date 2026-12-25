// What a body can take, as the metadata has it (docs/INTEGRATION.md, Limits of a pose): the range of each rotation, what
// the rotations leave each other and the shapes that keep the body's parts out of each other. The port of `Together` in
// pipeline/limits.py; both answer the cases of tests/data/joint_rules.json.
import * as THREE from "three";
import { solveLinear } from "./algebra";
import type { Meta, RotationSum, RuleTable } from "./meta";
import type { Angles, Rig } from "./rig";

export type Level = "easy" | "limit";

/** What a pose lies outside of: a rotation's range (`rule` "range"), a rule by its name, or two shapes ("contact"). */
export interface Breach {
  rule: string;
  /** The rotations it is about, or the two shapes. */
  of: string[];
  /** How far outside: degrees, for shapes metres. */
  by: number;
}

/** A rotation that may give way where a pose is brought back inside. */
export interface Yields {
  joint: string;
  dof: string;
  /** The one rule it gives way to; without it all. */
  rule?: string;
}

interface Sum {
  at: number[];
  weights: number[];
}

interface Table {
  by: Sum[];
  at: number[][];
  easy?: RuleTable["limit"];
  limit: RuleTable["limit"];
}

interface Rule {
  parts: { of: Sum; min?: Table[]; max?: Table[] }[];
  until?: { easy?: number; limit: number };
  period?: number;
}

/** One thing asked of a pose; its excess is how far the pose lies past it, below 0 inside. */
interface Term {
  rule: string;
  of: string[];
  /** The joints it depends on: a rotation of none of them leaves it as it is. */
  joints: Set<number>;
  excess: (level: Level) => number;
}

/** An upper arm: its place in the pose asked and its directions at rest (`jointRules.arms`). */
interface Arm {
  joint: number;
  at: number; // of `lift`; `plane`, `turn` and `rhythm` follow
  bone: THREE.Vector3;
  fore: THREE.Vector3;
  left: boolean;
}

/** A joint that carries shapes, or one it hangs from: how it lies in the pose asked. */
interface Link {
  parent: Link | null;
  offset: THREE.Vector3;
  axes: [THREE.Vector3, number][]; // each with its place in the pose asked
  turn: THREE.Quaternion; // in its parent
  rotation: THREE.Quaternion; // in the world
  position: THREE.Vector3;
}

const ARM = ["lift", "plane", "turn", "rhythm"];
const SLACK = 1e-6; // degrees or metres past an end that count as on it
const STEP = 1.5; // degrees between the values `room` looks at before it closes in on an end
const CLOSE = 1e-3; // degrees within which it finds the end
const { radToDeg: deg, degToRad: rad, clamp } = THREE.MathUtils;
const _q = new THREE.Quaternion();
const _u = new THREE.Vector3();
const _f = new THREE.Vector3();
const _h = new THREE.Vector3();

/** The entry of a grid that a value comes after, and its share of the way to the next; held at both ends. */
function between(x: number, grid: number[]): [number, number] {
  let k = 0;
  while (k < grid.length - 2 && x >= grid[k + 1]) k++;
  return [k, clamp((x - grid[k]) / (grid[k + 1] - grid[k]), 0, 1)];
}

/** The distance between two lines, each from one end to the other. */
function apart(a: THREE.Vector3, aEnd: THREE.Vector3, b: THREE.Vector3, bEnd: THREE.Vector3): number {
  const [ux, uy, uz] = [aEnd.x - a.x, aEnd.y - a.y, aEnd.z - a.z];
  const [vx, vy, vz] = [bEnd.x - b.x, bEnd.y - b.y, bEnd.z - b.z];
  const [wx, wy, wz] = [a.x - b.x, a.y - b.y, a.z - b.z];
  const uu = ux * ux + uy * uy + uz * uz;
  const vv = vx * vx + vy * vy + vz * vz;
  const uv = ux * vx + uy * vy + uz * vz;
  const uw = ux * wx + uy * wy + uz * wz;
  const vw = vx * wx + vy * wy + vz * wz;
  const det = uu * vv - uv * uv;
  let s = det < 1e-12 ? 0 : clamp((uv * vw - uw * vv) / det, 0, 1);
  let t = (uv * s + vw) / vv;
  if (t < 0) [s, t] = [clamp(-uw / uu, 0, 1), 0];
  else if (t > 1) [s, t] = [clamp((uv - uw) / uu, 0, 1), 1];
  return Math.hypot(wx + s * ux - t * vx, wy + s * uy - t * vy, wz + s * uz - t * vz);
}

export class Together {
  readonly #rig: Rig;
  readonly #column = new Map<string, number>(); // "joint.rotation" → its place in `#row`
  readonly #row: Float64Array; // the pose asked: its named rotations and the arms' own angles
  readonly #driven: Float64Array; // what the shoulder rhythm and other rotations add to them
  readonly #terms: Term[] = [];
  readonly #arms: Arm[];
  readonly #turns = new Map<string, Rule>(); // by upper arm: its rule `arm_turn`
  // by upper arm: the links that carry it, from the trunk outwards, and what the shoulder rhythm adds to them
  readonly #girdles: { arm: Arm; link: Link; carry: Link[]; turns: { at: number; part: number }[] }[] = [];
  readonly #axes = new Map<number, [THREE.Vector3, number][]>(); // by joint
  readonly #links = new Map<number, Link>(); // by joint, parents before their children
  readonly #shapes: { joint: number; link: Link; ends: THREE.Vector3[]; at: THREE.Vector3[] }[] = [];
  #placed = false; // whether the links and shapes lie as the pose asked has them

  constructor(rig: Rig, meta: Meta) {
    this.#rig = rig;
    const arms = Object.entries(meta.jointRules?.arms ?? {});
    const named = [
      ...rig.joints.flatMap((j) => j.dof.map(([dof]) => `${j.name}.${dof}`)),
      ...arms.flatMap(([arm]) => ARM.map((what) => `${arm}.${what}`)),
    ];
    named.forEach((key, k) => this.#column.set(key, k));
    this.#row = new Float64Array(named.length);
    this.#driven = new Float64Array(named.length);
    this.#arms = arms.map(([arm, { bone, fore }]) => ({
      joint: rig.index.get(arm)!,
      at: this.#column.get(`${arm}.lift`)!,
      bone: new THREE.Vector3(...bone),
      fore: new THREE.Vector3(...fore),
      left: arm.endsWith("_l"),
    }));
    for (const j of rig.joints) {
      for (const [dof, range] of Object.entries(j.limits)) {
        const at = this.#column.get(`${j.name}.${dof}`)!;
        this.#terms.push({
          rule: "range",
          of: [`${j.name}.${dof}`],
          joints: new Set([j.index]),
          excess: (level) => Math.max(range[level][0] - this.#row[at], this.#row[at] - range[level][1]),
        });
      }
    }
    for (const { name, parts, until, period } of meta.jointRules?.rules ?? []) {
      const ends = (tables?: RuleTable[]) => tables?.map((t) => ({ ...t, by: t.by.map((sum) => this.#sum(sum)) }));
      const rule = {
        parts: parts.map((p) => ({ of: this.#sum(p.of), min: ends(p.min), max: ends(p.max) })),
        until,
        period,
      };
      if (name === "arm_turn") {
        const [turn] = Object.keys(parts[0].of);
        this.#turns.set(turn.slice(0, turn.lastIndexOf(".")), rule);
      }
      const keys = parts.flatMap((p) => [p.of, ...[...(p.min ?? []), ...(p.max ?? [])].flatMap((t) => t.by)]);
      this.#terms.push({
        rule: name,
        of: parts.flatMap((p) => Object.keys(p.of)),
        joints: new Set(keys.flatMap((sum) => Object.keys(sum).map((key) => this.#jointOf(key)))),
        excess: (level) => this.#pastRule(rule, level),
      });
    }
    const place = new Map((meta.contact?.shapes ?? []).map((shape, k) => [shape.name, k]));
    for (const { joint, ends } of meta.contact?.shapes ?? []) {
      const j = rig.index.get(joint)!;
      this.#shapes.push({
        joint: j,
        link: this.#link(j),
        ends: ends.map((end) => new THREE.Vector3(...end).sub(rig.joints[j].position)),
        at: [new THREE.Vector3(), new THREE.Vector3()],
      });
    }
    for (const arm of this.#shapes.length ? this.#arms : []) {
      const carry = rig.girdle(arm.joint).map((joint) => this.#link(joint));
      const turns = rig.turned(arm.joint).map(({ joint, dof, part }) => {
        return { at: this.#column.get(`${rig.joints[joint].name}.${dof}`)!, part };
      });
      this.#girdles.push({ arm, link: this.#link(arm.joint), carry, turns });
    }
    for (const { overlap, of } of meta.contact?.pairs ?? []) {
      for (const pair of of) {
        const [a, b] = pair.map((name) => place.get(name)!);
        const near = meta.contact!.shapes[a].radius + meta.contact!.shapes[b].radius - overlap;
        this.#terms.push({
          rule: "contact",
          of: [...pair],
          joints: this.#between(this.#shapes[a].joint, this.#shapes[b].joint),
          excess: () => {
            this.#place();
            const [one, other] = [this.#shapes[a].at, this.#shapes[b].at];
            return near - apart(one[0], one[1], other[0], other[1]);
          },
        });
      }
    }
  }

  /** The upper arms, whose `rotation` follows where the others take them (`turnAlong`). */
  get arms(): string[] {
    return [...this.#turns.keys()];
  }

  /**
   * The `rotation` of an upper arm whose others go from `start` to `next`: it changes by what a body turns the arm on
   * that way by itself, so what was turned by hand stays on top. `now`: the pose shown, whose way round it keeps to.
   */
  turnAlong(arm: string, start: Angles, now: Angles, next: Angles): number {
    const [was, shown] = [start, now].map((angles) => angles[arm]?.rotation ?? 0);
    const turned = was + this.#natural(arm, next, shown) - this.#natural(arm, start, was);
    return clamp(turned, ...this.#rig.limit(this.#rig.index.get(arm)!, "rotation"));
  }

  /** All that a pose lies outside of, in the order of the ranges, the rules and the shapes; [] for one inside. */
  outside(angles: Angles, level: Level = "limit"): Breach[] {
    this.#take(angles);
    return this.#terms.flatMap(({ rule, of, excess }) => {
      const by = excess(level);
      return by > SLACK ? [{ rule, of, by }] : [];
    });
  }

  /**
   * The lowest and the highest angle a rotation may take round the one it has, with the others as they are: until
   * something the pose lies outside of gets worse or something new is added. A pose outside so stays or comes back.
   * `but`: a rule not asked, where another rotation follows it (`yielded`).
   */
  room(joint: string, dof: string, angles: Angles, level: Level = "limit", but?: string): [number, number] {
    this.#take(angles);
    const at = this.#column.get(`${joint}.${dof}`)!;
    const now = this.#row[at];
    const j = this.#rig.index.get(joint)!;
    const asked = this.#terms.filter((t) => t.joints.has(j) && t.rule !== but);
    const most = asked.map((t) => Math.max(t.excess(level), 0) + SLACK);
    const free = (value: number) => {
      this.#set(at, value, j);
      return asked.every((t, k) => t.excess(level) <= most[k]);
    };
    const [low, high] = this.#rig.joints[j].limits[dof]?.[level] ?? [-180, 180];
    return [Math.min(low, now), Math.max(high, now)].map((end) => {
      const steps = Math.ceil(Math.abs(end - now) / STEP);
      let inside = now;
      let past: number | null = null;
      for (let i = 1; i <= steps && past === null; i++) {
        const value = now + ((end - now) * i) / steps;
        if (free(value)) inside = value;
        else past = value;
      }
      while (past !== null && Math.abs(past - inside) >= CLOSE) {
        const middle = (inside + past) / 2;
        if (free(middle)) inside = middle;
        else past = middle;
      }
      return inside;
    }) as [number, number];
  }

  /** `next`, or the last pose on the straight way there from `from` that is no farther outside than `from` is. */
  toward(from: Angles, next: Angles): Angles {
    const most = this.#most(from);
    if (this.#inside(next, most)) return next;
    let [inside, past] = [0, 1];
    for (let i = 0; i < 12; i++) {
      const middle = (inside + past) / 2;
      if (this.#inside(mixed(from, next, middle), most)) inside = middle;
      else past = middle;
    }
    return inside ? mixed(from, next, inside) : from;
  }

  /**
   * `next` brought to where it is no farther outside than `from` is, by the rotations `yielding`, as little as they
   * can. Where that does not get there, as far on the way from `from` as it can go. `ease`: how much each of them, or
   * two of them together, may turn for the same cost (a symmetric matrix); alike without it.
   */
  yielded(
    from: Angles,
    next: Angles,
    yielding: Yields[],
    ease: number[][] = yielding.map((_, i) => yielding.map((_, k) => (i === k ? 1 : 0))),
  ): Angles {
    const most = this.#most(from);
    if (this.#inside(next, most)) return next;
    const H = 0.25; // degrees, for the numerical derivative
    const pose = copy(next);
    const refs = yielding.map((y) => {
      const [low, high] = this.#rig.limit(this.#rig.index.get(y.joint)!, y.dof);
      const was = from[y.joint]?.[y.dof] ?? 0;
      return { ...y, low: Math.min(low, was), high: Math.max(high, was) };
    });
    for (let round = 0; round < 8; round++) {
      this.#take(pose);
      const past = this.#terms
        .map((term, k) => ({ term, by: term.excess("limit") - most[k], size: term.rule === "contact" ? 1000 : 1 }))
        .filter(({ by }) => by > SLACK);
      if (!past.length) return pose;
      const slopes = refs.map((y) => {
        const at = this.#column.get(`${y.joint}.${y.dof}`)!;
        const was = this.#row[at];
        const j = this.#rig.index.get(y.joint)!;
        this.#set(at, was + H, j);
        const slope = past.map(({ term, by, size }) => {
          if (!term.joints.has(j) || (y.rule && y.rule !== term.rule)) return 0;
          return ((term.excess("limit") - most[this.#terms.indexOf(term)] - by) / H) * size;
        });
        this.#set(at, was, j);
        return slope;
      });
      // the cheapest step that takes all of them back to their ends
      const pulled = ease.map((row) => past.map((_, a) => row.reduce((sum, v, k) => sum + v * slopes[k][a], 0)));
      const grip = past.map((_, a) => past.map((_, b) => slopes.reduce((sum, s, i) => sum + s[a] * pulled[i][b], 0)));
      const size = Math.max(...grip.map((row, a) => row[a]));
      if (size < 1e-12) break;
      grip.forEach((row, a) => (row[a] += 1e-6 * size));
      const pull = solveLinear(
        grip,
        past.map(({ by, size: unit }) => by * unit + 0.02),
      );
      refs.forEach((y, i) => {
        const step = pull.reduce((sum, v, a) => sum + v * pulled[i][a], 0);
        const was = pose[y.joint]?.[y.dof] ?? 0;
        (pose[y.joint] ??= {})[y.dof] = clamp(was - clamp(step, -10, 10), y.low, y.high);
      });
    }
    if (this.#inside(pose, most)) return pose;
    return this.toward(from, next);
  }

  /**
   * The least `rotation` that keeps an upper arm in the middle third between the easy ends of its turn, wherever its
   * other rotations have it; of the ways round there the one nearest to `shown`. In whole degrees, as a file has them.
   */
  #natural(arm: string, angles: Angles, shown: number): number {
    this.#take(angles);
    const [{ of, min, max }] = this.#turns.get(arm)!.parts;
    const [low, high] = [this.#end(min, "easy")!, this.#end(max, "easy")!];
    let middle = (low + high) / 2 - this.#value(of) + (angles[arm]?.rotation ?? 0);
    middle -= 360 * Math.round((middle - shown) / 360);
    const sixth = (high - low) / 6;
    const least = clamp(
      clamp(0, middle - sixth, middle + sixth),
      ...this.#rig.easy(this.#rig.index.get(arm)!, "rotation"),
    );
    return Math.round(least);
  }

  #most(angles: Angles): number[] {
    this.#take(angles);
    return this.#terms.map((t) => Math.max(t.excess("limit"), 0));
  }

  #inside(angles: Angles, most: number[]): boolean {
    this.#take(angles);
    return this.#terms.every((t, k) => t.excess("limit") <= most[k] + SLACK);
  }

  /** The pose the terms are asked about. */
  #take(angles: Angles) {
    this.#row.fill(0);
    for (const [joint, turns] of Object.entries(angles)) {
      for (const [dof, value] of Object.entries(turns)) {
        const at = this.#column.get(`${joint}.${dof}`);
        if (at !== undefined) this.#row[at] = value;
      }
    }
    for (const arm of this.#arms) this.#measure(arm);
    this.#placed = false;
  }

  /** One rotation of it changed; `joint`: whose it is. */
  #set(at: number, value: number, joint: number) {
    this.#row[at] = value;
    const arm = this.#arms.find((a) => a.joint === joint);
    if (arm) this.#measure(arm);
    this.#placed = false;
  }

  /** The rotation the pose asked gives a joint. */
  #compose(axes: [THREE.Vector3, number][], out: THREE.Quaternion): THREE.Quaternion {
    out.identity();
    for (const [axis, at] of axes) {
      const angle = this.#row[at] + this.#driven[at];
      if (angle) out.multiply(_q.setFromAxisAngle(axis, rad(angle)));
    }
    return out;
  }

  /** The axes of a joint's rotations, each with its place in the pose asked. */
  #axesOf(joint: number): [THREE.Vector3, number][] {
    let axes = this.#axes.get(joint);
    if (!axes) {
      const { name, dof } = this.#rig.joints[joint];
      axes = dof.map(([rotation, axis]) => [axis, this.#column.get(`${name}.${rotation}`)!]);
      this.#axes.set(joint, axes);
    }
    return axes;
  }

  /** An arm's own angles: where it points, how far it is turned there, what the shoulder rhythm adds. */
  #measure({ joint, at, bone, fore, left }: Arm) {
    const turn = this.#compose(this.#axesOf(joint), new THREE.Quaternion());
    const [u, f] = [_u.copy(bone).applyQuaternion(turn), _f.copy(fore).applyQuaternion(turn)];
    if (left) [u.x, f.x] = [-u.x, -f.x]; // in the mirror a left arm is a right one
    const length = Math.hypot(u.x, u.z);
    const upright = length < 1e-6; // straight down or up: read as out to the side
    const level = upright ? _h.set(0, 0, 1) : _h.set(u.z / length, 0, -u.x / length);
    this.#row[at] = deg(Math.acos(clamp(-u.y, -1, 1)));
    this.#row[at + 1] = upright ? 0 : deg(Math.atan2(u.z, -u.x));
    const across = f.dot(level);
    this.#row[at + 2] = deg(Math.atan2(f.dot(u.cross(level)), across));
    this.#row[at + 3] = this.#rig.rhythm(this.#rig.joints[joint].name, turn);
  }

  /** The link of a joint, with those it hangs from. */
  #link(joint: number): Link {
    const known = this.#links.get(joint);
    if (known) return known;
    const { parent, offset } = this.#rig.joints[joint];
    const link = {
      parent: parent < 0 ? null : this.#link(parent),
      offset,
      axes: this.#axesOf(joint),
      turn: new THREE.Quaternion(),
      rotation: new THREE.Quaternion(),
      position: new THREE.Vector3(),
    };
    this.#links.set(joint, link);
    return link;
  }

  /** Puts the shapes where the pose asked has them, as `Rig.solve` and `Rig.world` do for all joints. */
  #place() {
    if (this.#placed) return;
    this.#placed = true;
    this.#driven.fill(0);
    for (const { joint, dof, of, by, share } of this.#rig.brought) {
      this.#driven[this.#column.get(`${joint}.${dof}`)!] += share * this.#row[this.#column.get(`${of}.${by}`)!];
    }
    for (const { arm, turns } of this.#girdles) {
      for (const { at, part } of turns) this.#driven[at] += part * this.#row[arm.at + 3];
    }
    for (const link of this.#links.values()) this.#compose(link.axes, link.turn);
    for (const { link, carry } of this.#girdles) {
      _q.identity();
      for (const { turn } of carry) _q.multiply(turn); // the arm keeps the direction it was given
      link.turn.premultiply(_q.invert());
    }
    for (const { parent, offset, turn, rotation, position } of this.#links.values()) {
      if (!parent) {
        rotation.copy(turn);
        position.copy(offset);
      } else {
        rotation.multiplyQuaternions(parent.rotation, turn);
        position.copy(offset).applyQuaternion(parent.rotation).add(parent.position);
      }
    }
    for (const { link, ends, at } of this.#shapes) {
      ends.forEach((end, k) => at[k].copy(end).applyQuaternion(link.rotation).add(link.position));
    }
  }

  #sum(sum: RotationSum): Sum {
    return { at: Object.keys(sum).map((key) => this.#column.get(key)!), weights: Object.values(sum) };
  }

  #jointOf(key: string): number {
    return this.#rig.index.get(key.slice(0, key.lastIndexOf(".")))!;
  }

  /** The joints between two: those that move one of them against the other. */
  #between(a: number, b: number): Set<number> {
    const up = (j: number) => {
      const chain = [];
      for (let k = j; k >= 0; k = this.#rig.joints[k].parent) chain.push(k);
      return chain;
    };
    const [one, other] = [up(a), up(b)];
    return new Set([...one.filter((j) => !other.includes(j)), ...other.filter((j) => !one.includes(j))]);
  }

  #value({ at, weights }: Sum): number {
    let sum = 0;
    for (let k = 0; k < at.length; k++) sum += this.#row[at[k]] * weights[k];
    return sum;
  }

  #read(table: Table, level: Level): number {
    const values = table[level]!;
    if (typeof values === "number") return values;
    const [i, s] = between(this.#value(table.by[0]), table.at[0]);
    if (table.by.length === 1) return (values[i] as number) * (1 - s) + (values[i + 1] as number) * s;
    const [j, t] = between(this.#value(table.by[1]), table.at[1]);
    const row = (k: number) => (values[k] as number[])[j] * (1 - t) + (values[k] as number[])[j + 1] * t;
    return row(i) * (1 - s) + row(i + 1) * s;
  }

  #end(tables: Table[] | undefined, level: Level): number | null {
    if (!tables || tables[0][level] === undefined) return null;
    return tables.reduce((sum, table) => sum + this.#read(table, level), 0);
  }

  #pastRule({ parts, until, period }: Rule, level: Level): number {
    if (parts.length > 1) {
      // an oval: along the line from its middle through the pose, how far past its edge
      let [share, far] = [0, 0];
      for (const { of, min, max } of parts) {
        const value = this.#value(of);
        share += (value / this.#end(value > 0 ? max : min, level)!) ** 2;
        far += value ** 2;
      }
      return share > 0 ? Math.sqrt(far) * (1 - 1 / Math.sqrt(share)) : -Infinity;
    }
    const [{ of, min, max }] = parts;
    const [low, high] = [this.#end(min, level), this.#end(max, level)];
    let value = this.#value(of);
    if (period && low !== null && high !== null) {
      const middle = (low + high) / 2;
      value -= period * Math.floor((value - middle + period / 2) / period); // the turn nearest to it
    }
    const end = until?.[level];
    if (end !== undefined && value >= end) return -Infinity;
    return Math.max(low === null ? -Infinity : low - value, high === null ? -Infinity : value - high);
  }
}

const copy = (angles: Angles): Angles =>
  Object.fromEntries(Object.entries(angles).map(([joint, turns]) => [joint, { ...turns }]));

/** The pose a share of the way from one to another, angle by angle. */
function mixed(from: Angles, to: Angles, share: number): Angles {
  const out = copy(from);
  for (const joint of new Set([...Object.keys(from), ...Object.keys(to)])) {
    for (const dof of new Set([...Object.keys(from[joint] ?? {}), ...Object.keys(to[joint] ?? {})])) {
      const was = from[joint]?.[dof] ?? 0;
      (out[joint] ??= {})[dof] = was + ((to[joint]?.[dof] ?? 0) - was) * share;
    }
  }
  return out;
}
