import * as THREE from "three";
import { rest, run } from "./glide";
import type { Vec3 } from "./meta";
import type { Rig } from "./rig";

export interface Posed {
  turns: THREE.Quaternion[];
  root: Vec3;
}

type World = ReturnType<Rig["world"]>;

const SHORT = 0.36;
const LONGER = 0.24;
const LONG = 0.95;
const FASTEST = 4;
const SOFT = 0.012;
const TURNED = Math.PI * 0.97;
const SAME = 1e-4;

const _q = new THREE.Quaternion();
const _v = new THREE.Vector3();

function vectorOf(q: THREE.Quaternion): THREE.Vector3 {
  const sign = q.w < 0 ? -1 : 1;
  const sine = Math.hypot(q.x, q.y, q.z);
  const by = sine < 1e-9 ? 2 : (2 * Math.atan2(sine, Math.abs(q.w))) / sine;
  return new THREE.Vector3(q.x, q.y, q.z).multiplyScalar(sign * by);
}

function theOtherWay(turn: THREE.Vector3): THREE.Vector3 {
  return turn.clone().multiplyScalar(1 - (2 * Math.PI) / turn.length());
}

function turnOf(vector: THREE.Vector3, out = new THREE.Quaternion()): THREE.Quaternion {
  const angle = vector.length();
  return angle < 1e-9 ? out.identity() : out.setFromAxisAngle(_v.copy(vector).divideScalar(angle), angle);
}

function shifted(w: THREE.Vector3, v: THREE.Vector3, back = false): THREE.Vector3 {
  const angle = w.length();
  if (angle < 1e-6) return v.clone();
  const [a, b] = back
    ? [-0.5, (1 - (angle * Math.sin(angle)) / (2 * (1 - Math.cos(angle)))) / angle ** 2]
    : [(1 - Math.cos(angle)) / angle ** 2, (angle - Math.sin(angle)) / angle ** 3];
  const once = w.clone().cross(v);
  return v.clone().addScaledVector(once, a).addScaledVector(w.clone().cross(once), b);
}

function screwOf(from: Posed, to: Posed): { turn: THREE.Vector3; shift: THREE.Vector3 } {
  const back = from.turns[0].clone().multiply(_q.copy(to.turns[0]).invert());
  const shortest = vectorOf(back);
  const turn = shortest.length() > TURNED && shortest.x > 0 ? theOtherWay(shortest) : shortest;
  const moved = new THREE.Vector3(...from.root).sub(new THREE.Vector3(...to.root).applyQuaternion(back));
  return { turn, shift: shifted(turn, moved, true) };
}

function speedOf(left: THREE.Vector3, was: THREE.Vector3, step: number, seconds: number): THREE.Vector3 {
  const speed = left.clone().sub(was).divideScalar(step);
  const most = (FASTEST * left.length()) / seconds;
  return speed.length() > most ? speed.setLength(most) : speed;
}

const alike = (turn: THREE.Vector3, to: THREE.Vector3) =>
  turn.dot(to) < 0 && turn.length() + to.length() > Math.PI ? theOtherWay(turn) : turn;

export interface Walker {
  rig: Rig;
  lowest(world: World): number;
}

export class Passage {
  readonly seconds: number;
  readonly still: boolean;
  readonly #walker: Walker;
  readonly #left: (THREE.Vector3 | null)[];
  readonly #speed: (THREE.Vector3 | null)[];
  readonly #body: ReturnType<typeof screwOf>;
  readonly #drift: ReturnType<typeof screwOf>;
  readonly #floor: [from: number, to: number];

  constructor(
    walker: Walker,
    from: Posed,
    to: Posed,
    { before, seconds }: { before?: { posed: Posed; step: number } | null; seconds?: number } = {},
  ) {
    this.#walker = walker;
    const { rig } = walker;
    const [start, goal] = [from, to].map(({ turns, root }) => rig.world(turns, root));
    const far = Math.max(...start.position.map((p, j) => p.distanceTo(goal.position[j])));
    this.seconds = seconds ?? Math.min(SHORT + LONGER * far, LONG);
    this.#floor = [Math.min(0, walker.lowest(start)), Math.min(0, walker.lowest(goal))];
    const missing = (posed: Posed) =>
      rig.joints.map((j, i) => {
        if (i === 0 || j.ease || j.keeps !== undefined) return null;
        const left = vectorOf(posed.turns[i].clone().multiply(_q.copy(to.turns[i]).invert()));
        if (j.dof.length !== 1) return left;
        const [[name, axis]] = j.dof;
        const [now, then] = [posed, to].map(({ turns }) => rig.decompose(i, turns[i])[name]);
        const leavesItsRange = Math.abs(now - then) > 90 && (now - then) * left.dot(axis) < 0;
        return leavesItsRange ? theOtherWay(left) : left;
      });
    this.#left = missing(from);
    this.still = far < SAME && this.#left.every((left) => !left || left.length() < SAME);
    const was = before ? missing(before.posed) : this.#left;
    const step = before?.step ?? 1;
    this.#speed = this.#left.map((left, i) => left && speedOf(left, alike(was[i]!, left), step, this.seconds));
    this.#body = screwOf(from, to);
    const body = before ? screwOf(before.posed, to) : this.#body;
    this.#drift = {
      turn: speedOf(this.#body.turn, alike(body.turn, this.#body.turn), step, this.seconds),
      shift: speedOf(this.#body.shift, body.shift, step, this.seconds),
    };
  }

  at(t: number, to: Posed): Posed {
    const s = Math.min(t / this.seconds, 1);
    if (s >= 1) return to;
    const [part, push] = [rest(s), run(s) * this.seconds];
    const { rig } = this.#walker;
    const now = (left: THREE.Vector3, speed: THREE.Vector3) =>
      left.clone().multiplyScalar(part).addScaledVector(speed, push);
    const turns = to.turns.map((q, i) => {
      const left = this.#left[i];
      return left ? turnOf(now(left, this.#speed[i]!)).multiply(q) : q.clone();
    });
    const turn = now(this.#body.turn, this.#drift.turn);
    const shift = shifted(turn, now(this.#body.shift, this.#drift.shift));
    const q = turnOf(turn);
    turns[0].copy(q).multiply(to.turns[0]);
    rig.settled(turns);
    const root = new THREE.Vector3(...to.root).applyQuaternion(q).add(shift);
    const floor = this.#floor[0] * part + this.#floor[1] * (1 - part);
    const under = floor - this.#walker.lowest(rig.world(turns, root.toArray() as Vec3));
    const soft = SOFT * 4 * part * (1 - part);
    if (under > soft) root.y += under - soft / 2;
    else if (under > 0) root.y += under ** 2 / (2 * soft);
    return { turns, root: root.toArray() as Vec3 };
  }
}
