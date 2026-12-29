// The lines along which the muscles pull and each one's lever arm about every turn that the body is balanced in, from the
// metadata (`muscles`). The same as pipeline/pulls.py, which says how they are found, checked against it.
import * as THREE from "three";
import { cross, dot, plus, times } from "./algebra";
import type { Meta, Vec3 } from "./meta";
import type { Rig } from "./rig";

type World = ReturnType<Rig["world"]>;
type Side = "r" | "l";

/**
 * A way in which the body has to be in balance: a turn about an axis at a joint, or a slide along one, of the whole body
 * and of a shoulder blade on the ribs.
 */
export interface Turn {
  part: string;
  side: Side | "";
  what: string;
  kind: "slide" | "about" | "hinge" | "fingers";
  joint: number;
  /** x, y or z of the joint's parent; for a hinge and the fingers a rotation. */
  axis: string;
  /** Newtons, or newton metres, by which it may stay out of balance at little cost. */
  reserve: number;
}

/** The turns' axes in a posed figure, and a point on each, three numbers a turn. */
export interface Axes {
  axis: Float64Array;
  at: Float64Array;
}

/** Where a line acts on the body: a joint with whose rotation, or a `share` of it, what it acts on turns. */
interface Act {
  joint: number;
  share: number;
  /** Where its force and moment are summed: on the joint and, of what turns with a share alone, on the one before. */
  own: number;
  above: number;
}

/** What a line winds round: a ball with the side `way`, or a drum about the axis `way`, by `rest` radians at rest. */
interface Wind {
  joint: number;
  above: number;
  radius: number;
  drum: boolean;
  way: Vec3;
  rest: number;
  /** 1 where the place after it turns with the joint, -1 where the one before it does. */
  sense: number;
  pressed: Act;
  held: Act;
}

/** The way of a line from one of its places to the next. */
interface Segment {
  from: Act;
  to: Act;
  winds: Wind[];
}

interface Place {
  joint: number;
  offset: Vec3;
}

const NEAR = 6; // how sharply what a line winds round gives way to a place nearer to its middle than its radius
const FINGERS = ["index", "middle", "ring", "little"];

const size = (v: Vec3) => Math.hypot(v[0], v[1], v[2]);

function rotated({ x, y, z, w }: THREE.Quaternion, v: Vec3): Vec3 {
  const t = times(cross([x, y, z], v), 2);
  return plus(plus(v, t, w), cross([x, y, z], t));
}

/** `v` turned by `angle` about a unit axis. */
function about(axis: Vec3, angle: number, v: Vec3): Vec3 {
  const cosine = Math.cos(angle);
  return plus(plus(times(v, cosine), cross(axis, v), Math.sin(angle)), axis, (1 - cosine) * dot(axis, v));
}

/** Every turn, in the order of pipeline/pulls.py. */
function turnsOf(rig: Rig): Turn[] {
  const out: Turn[] = [];
  const put = (
    part: string,
    side: Turn["side"],
    joint: string,
    kind: Turn["kind"],
    turns: [string, string, number][], // axis, what, reserve
  ) => {
    for (const [axis, what, reserve] of turns)
      out.push({ part, side, what, kind, joint: rig.index.get(joint)!, axis, reserve });
  };
  const xyz = (names: string[], ...reserve: number[]) =>
    names.map((what, k): [string, string, number] => ["xyz"[k], what, reserve[k]]);
  const root = rig.joints[0].name;
  put("body", "", root, "slide", xyz(["slide x", "slide y", "slide z"], 8, 8, 8));
  put("body", "", root, "about", xyz(["x", "y", "z"], 4, 4, 4));
  const back = ["flexion", "rotation", "side"];
  for (const part of ["spine_01", "spine_02", "spine_03"]) put(part, "", part, "about", xyz(back, 4, 6, 4));
  for (const part of ["neck_01", "neck_02", "head"]) put(part, "", part, "about", xyz(back, 4, 4, 4));
  for (const s of ["r", "l"] as const) {
    put("blade", s, `scapula_${s}`, "about", xyz(["x", "y", "z"], 8, 5, 5));
    put("blade", s, `scapula_${s}`, "slide", xyz(["slide x", "slide y", "slide z"], 40, 40, 40));
    put("shoulder", s, `upper_arm_${s}`, "about", xyz(["x", "y", "z"], 2, 2, 2));
    const hinge = (part: string, joint: string, what: string, reserve: number) =>
      put(part, s, `${joint}_${s}`, "hinge", [[what, what, reserve]]);
    hinge("elbow", "forearm", "flexion", 1);
    hinge("forearm", "radius", "supination", 6);
    hinge("wrist", "hand", "flexion", 1);
    hinge("wrist", "hand", "deviation", 25);
    put("fingers", s, `hand_${s}`, "fingers", [["flexion", "flexion", 1]]);
    put("hip", s, `thigh_${s}`, "about", xyz(["flexion", "rotation", "abduction"], 2, 2, 2));
    hinge("knee", "shin", "flexion", 2);
    hinge("ankle", "foot", "dorsiflexion", 2);
    hinge("ankle", "foot", "inversion", 3);
  }
  return out;
}

export class Pulls {
  readonly turns: Turn[];
  readonly lines: { muscle: string; side: Side; newtons: number }[] = [];
  readonly #rig: Rig;
  readonly #places: Place[] = [];
  readonly #segments: { a: number; b: number; segment: Segment }[] = [];
  /** The line of each place that forces and moments are summed at. */
  readonly #sums: number[] = [];
  /** By turn: its axis in the frame of the joint that carries it, and what it is worked out from. */
  readonly #own: { axis: Vec3; frame: number; at: number[] }[];
  /** By turn: the sums on what it turns and, of a blade's, those on the collarbone that follows it. */
  readonly #turned: { sums: number[]; follow: number[] }[];
  /** The lever arms that no pose changes: [turn, line, metres]. */
  readonly #fixed: [number, number, number][] = [];
  /** Where the collarbone meets the blade, from the blade's joint, by side. */
  readonly #tip: Record<Side, Vec3>;

  constructor(meta: Meta, rig: Rig) {
    this.#rig = rig;
    this.turns = turnsOf(rig);
    const { lines, knuckles } = meta.muscles!;
    const joint = (name: string) => rig.index.get(name)!;
    const twin = new Map(meta.joints.map((j) => [j.name, j.mirror]));
    const below = rig.joints.map(({ index }) => {
      const under: boolean[] = [];
      for (const j of rig.joints) under.push(j.index === index || (j.parent >= 0 && under[j.parent]));
      return under;
    });
    const on: number[] = []; // the joint of each sum
    for (const { muscle, newtons, path } of lines)
      for (const side of ["r", "l"] as const) {
        const line = this.lines.push({ muscle, side, newtons }) - 1;
        const flip = side === "r" ? 1 : -1;
        const own = (name: string) => joint(side === "r" ? name : twin.get(name)!);
        const sums = new Map<number, number>();
        const sum = (at: number) => {
          if (!sums.has(at)) {
            sums.set(at, this.#sums.push(line) - 1);
            on.push(at);
          }
          return sums.get(at)!;
        };
        const act = (at: number, part = 1): Act => {
          const { ease } = rig.joints[at];
          const [j, share] = ease ? [ease.of, ease.share] : [at, part];
          return { joint: j, share, own: sum(j), above: share < 1 ? sum(rig.joints[j].parent) : -1 };
        };
        path.forEach((place, k) => {
          const [x, y, z] = place.offset;
          const here = this.#places.push({ joint: own(place.joint), offset: [flip * x, y, z] }) - 1;
          if (!k) return;
          const winds = (place.winds ?? []).map((w): Wind => {
            const at = own(w.joint);
            const above = rig.joints[at].parent;
            const drum = "axis" in w;
            const way: Vec3 = drum
              ? [w.axis[0], flip * w.axis[1], flip * w.axis[2]]
              : [flip * w.side[0], w.side[1], w.side[2]];
            // at the shoulder blade a line winds round the chest
            const pressed = act(drum || w.joint.startsWith("scapula") ? above : at);
            const sense = below[at][this.#places[here].joint] ? 1 : -1;
            return {
              joint: at,
              above,
              radius: w.radius,
              drum,
              way,
              rest: drum ? w.rest : 0,
              sense,
              pressed,
              held: act(at, 0.5),
            };
          });
          const segment = { from: act(this.#places[here - 1].joint), to: act(this.#places[here].joint), winds };
          this.#segments.push({ a: here - 1, b: here, segment });
        });
      }

    this.#own = this.turns.map((t) => {
      if (t.kind === "hinge" || t.kind === "fingers") {
        const fingers = t.kind === "fingers";
        const dof = rig.joints[fingers ? joint(`middle_01_${t.side}`) : t.joint].dof.find(([name]) => name === t.axis)!;
        return {
          axis: dof[1].toArray(),
          frame: fingers ? t.joint : rig.joints[t.joint].parent,
          at: fingers ? FINGERS.map((f) => joint(`${f}_01_${t.side}`)) : [t.joint],
        };
      }
      // the signs of the rig: the spine's side bend to the left; the hip's flexion, and of the right one all
      const against =
        (t.part.startsWith("spine") && t.axis === "z") || (t.part === "hip" && (t.axis === "x" || t.side === "r"));
      const axis = ["x", "y", "z"].map((a) => (a === t.axis ? (against ? -1 : 1) : 0)) as Vec3;
      return { axis, frame: rig.joints[t.joint].parent, at: [t.joint === 0 ? joint("pelvis") : t.joint] };
    });
    this.#turned = this.turns.map((t, i) => {
      if (t.kind === "fingers") {
        this.lines.forEach(({ muscle, side }, line) => {
          if (side === t.side && muscle in knuckles) this.#fixed.push([i, line, knuckles[muscle]]);
        });
        return { sums: [], follow: [] };
      }
      const collar = t.part === "blade" ? joint(`clavicle_${t.side}`) : -1;
      const [sums, follow, crossing] = [[] as number[], [] as number[], new Set<number>()];
      on.forEach((at, k) => {
        if (!below[t.joint][at]) crossing.add(this.#sums[k]);
      });
      on.forEach((at, k) => {
        if (at === collar) follow.push(k);
        else if (below[t.joint][at] && crossing.has(this.#sums[k])) sums.push(k); // a line all on one side does nothing
      });
      return { sums, follow };
    });
    const [x, y, z] = meta.drivers!.follow!.find((f) => f.of === "scapula")!.point;
    const tip = (side: Side, flip: number): Vec3 =>
      plus([flip * x, y, z], rig.joints[joint(`scapula_${side}`)].position.toArray(), -1);
    this.#tip = { r: tip("r", 1), l: tip("l", -1) };
  }

  axes(world: World): Axes {
    const [axis, at] = [new Float64Array(3 * this.turns.length), new Float64Array(3 * this.turns.length)];
    this.#own.forEach((own, i) => {
      axis.set(own.frame < 0 ? own.axis : rotated(world.rotation[own.frame], own.axis), 3 * i);
      let middle: Vec3 = [0, 0, 0];
      for (const j of own.at) middle = plus(middle, world.position[j].toArray(), 1 / own.at.length);
      at.set(middle, 3 * i);
    });
    return { axis, at };
  }

  /** By turn and line, row by row: the torque about each turn's axis, or the force along it, of one newton in each line. */
  arms(world: World, { axis, at }: Axes): Float64Array {
    const { force, moment } = this.#acting(world);
    const count = this.lines.length;
    const out = new Float64Array(this.turns.length * count);
    const add = (row: number, sums: number[], along: Vec3, round: Vec3) => {
      for (const k of sums) {
        const [a, b, c] = [3 * k, 3 * k + 1, 3 * k + 2];
        out[row + this.#sums[k]] +=
          force[a] * along[0] +
          force[b] * along[1] +
          force[c] * along[2] +
          moment[a] * round[0] +
          moment[b] * round[1] +
          moment[c] * round[2];
      }
    };
    this.turns.forEach((t, i) => {
      const { sums, follow } = this.#turned[i];
      const u: Vec3 = [axis[3 * i], axis[3 * i + 1], axis[3 * i + 2]];
      const c: Vec3 = [at[3 * i], at[3 * i + 1], at[3 * i + 2]];
      const slides = t.kind === "slide";
      add(i * count, sums, slides ? u : cross(c, u), slides ? [0, 0, 0] : u);
      if (!follow.length) return;
      // the collarbone keeps pointing at the blade
      const side = t.side as Side;
      const root = world.position[this.#rig.index.get(`clavicle_${side}`)!].toArray();
      const tip = plus(world.position[t.joint].toArray(), rotated(world.rotation[t.joint], this.#tip[side]));
      const bone = plus(tip, root, -1);
      const goes = slides ? u : cross(u, plus(tip, c, -1));
      const turn = times(cross(bone, goes), 1 / dot(bone, bone));
      add(i * count, follow, cross(root, turn), turn);
    });
    for (const [i, line, arm] of this.#fixed) out[i * count + line] = arm;
    return out;
  }

  /** The force and the moment about the origin by which one newton in each line pulls, summed by joint. */
  #acting(world: World) {
    const { joints } = this.#rig;
    const force = new Float64Array(3 * this.#sums.length);
    const moment = new Float64Array(3 * this.#sums.length);
    const local: THREE.Quaternion[] = [];
    const turnOf = (j: number) => {
      if (local[j]) return local[j];
      const q = world.rotation[joints[j].parent].clone().invert().multiply(world.rotation[j]);
      return (local[j] = q.w < 0 ? q.set(-q.x, -q.y, -q.z, -q.w) : q);
    };
    const add = (k: number, f: Vec3, m: Vec3) => {
      for (let i = 0; i < 3; i++) {
        force[3 * k + i] += f[i];
        moment[3 * k + i] += m[i];
      }
    };
    const act = ({ joint, share, own, above }: Act, f: Vec3, m: Vec3) => {
      if (share === 1) return add(own, f, m);
      const q = turnOf(joint);
      const half = Math.max(Math.atan2(size([q.x, q.y, q.z]), q.w), 1e-9);
      const axis = rotated(world.rotation[joints[joint].parent], times([q.x, q.y, q.z], 1 / Math.sin(half)));
      const felt = plus(m, cross(world.position[joint].toArray(), f), -1);
      const along = times(axis, dot(axis, felt));
      const across = about(axis, (1 - share) * half, plus(felt, along, -1));
      const part = plus(times(along, share), across, Math.sin(share * half) / Math.sin(half));
      add(own, [0, 0, 0], part);
      add(above, f, plus(m, part, -1));
    };

    const placed = this.#places.map(({ joint, offset }) =>
      plus(rotated(world.rotation[joint], offset), world.position[joint].toArray()),
    );
    for (const { a: from, b: to, segment } of this.#segments) {
      const [a, b] = [placed[from], placed[to]];
      const way = plus(b, a, -1);
      const along = times(way, 1 / Math.max(size(way), 1e-9));
      let [atA, atB] = [along, times(along, -1)];
      for (const wind of segment.winds) {
        const middle = world.position[wind.joint].toArray();
        const q = turnOf(wind.joint);
        const above = world.rotation[wind.above];
        const held = rotated(
          above,
          wind.drum ? wind.way : rotated(_half.set(q.x, q.y, q.z, q.w + 1).normalize(), wind.way),
        );
        const near = wind.rest + wind.sense * 2 * Math.atan2(dot([q.x, q.y, q.z], wind.way), q.w);
        const [byA, byB, bySide] = wound(plus(a, middle, -1), plus(b, middle, -1), held, near, wind);
        atA = plus(plus(atA, along, -1), byA, -1);
        atB = plus(plus(atB, along), byB, -1);
        // what is wound round takes what keeps the line in balance
        const turning = cross(held, times(bySide, -1));
        act(wind.pressed, plus(byA, byB), plus(plus(cross(a, byA), cross(b, byB)), turning, -1));
        act(wind.held, [0, 0, 0], turning);
      }
      act(segment.from, atA, cross(a, atA));
      act(segment.to, atB, cross(b, atB));
    }
    return { force, moment };
  }
}

const _half = new THREE.Quaternion();

/** The angle between unit directions, and how it grows as each of them turns. */
function between(x: Vec3, y: Vec3): [number, Vec3, Vec3] {
  const cosine = dot(x, y);
  const sine = size(cross(x, y));
  const over = 1 / Math.max(sine, 1e-9);
  return [
    Math.atan2(sine, cosine),
    times(plus(times(x, cosine), y, -1), over),
    times(plus(times(y, cosine), x, -1), over),
  ];
}

/** How the length of a line past what it winds round grows with its ends u and v, seen from the middle, and with `way`. */
function wound(u: Vec3, v: Vec3, way: Vec3, near: number, { radius: given, drum }: Wind): [Vec3, Vec3, Vec3] {
  const [alongU, alongV] = drum ? [dot(u, way), dot(v, way)] : [0, 0];
  const [flatU, flatV] = [plus(u, way, -alongU), plus(v, way, -alongV)];
  const [A, B] = [Math.max(size(flatU), 1e-9), Math.max(size(flatV), 1e-9)];
  const [eu, ev] = [times(flatU, 1 / A), times(flatV, 1 / B)];
  let [angle, turnU, turnV] = between(eu, ev);
  let bySide: Vec3 = [0, 0, 0];
  if (drum) {
    const off =
      THREE.MathUtils.euclideanModulo(Math.atan2(dot(cross(eu, ev), way), dot(eu, ev)) - near + Math.PI, 2 * Math.PI) -
      Math.PI;
    // an end that has come over to the other side of the axis brings the way back to that of the joint's turn
    const back = Math.abs(off) > Math.PI / 2;
    angle = near + (back ? Math.sign(off) * Math.PI - off : off);
    [turnU, turnV] = [cross(eu, way), cross(way, ev)].map((t) => times(t, back ? -1 : 1));
  } else {
    const [first, overU, sideU] = between(eu, way);
    const [second, overV, sideV] = between(ev, way);
    if (first + second > Math.PI) {
      angle += 2 * (first + second - Math.PI);
      [turnU, turnV, bySide] = [plus(turnU, overU, 2), plus(turnV, overV, 2), times(plus(sideU, sideV), 2)];
    }
  }

  const radius = given * ((given / A) ** NEAR + (given / B) ** NEAR + 1) ** (-1 / NEAR);
  const [byU, byV] = [radius / A, radius / B];
  const roundIt = angle - Math.acos(byU) - Math.acos(byV);
  let [flat, outU, outV, lever] = [0, 0, 0, radius];
  if (roundIt > 0) {
    const [up, down] = [Math.sqrt(1 - byU * byU), Math.sqrt(1 - byV * byV)];
    flat = A * up + B * down + radius * roundIt;
    [outU, outV] = [up + roundIt * byU ** (NEAR + 1), down + roundIt * byV ** (NEAR + 1)];
  } else {
    const cosine = Math.cos(angle);
    flat = Math.max(Math.sqrt(Math.max(A * A + B * B - 2 * A * B * cosine, 0)), 1e-9);
    [outU, outV, lever] = [(A - B * cosine) / flat, (B - A * cosine) / flat, (A * B * Math.sin(angle)) / flat];
  }
  const length = Math.max(Math.hypot(flat, alongV - alongU), 1e-9);
  const [share, lengthwise] = [flat / length, (alongV - alongU) / length];
  const growsU = plus(times(eu, share * outU), turnU, (share * lever) / A);
  const growsV = plus(times(ev, share * outV), turnV, (share * lever) / B);
  return [plus(growsU, way, drum ? -lengthwise : 0), plus(growsV, way, drum ? lengthwise : 0), times(bySide, lever)];
}
