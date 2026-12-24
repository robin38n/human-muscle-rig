// The way of a figure from what it shows to what was chosen (GLOSSARY.md, "Passage"; docs/adr/viewer-transitions.md). The
// pose chosen is the figure's at once; what is drawn starts where the figure was, as fast as it was moving, and what
// is missing goes away over a moment (engine/glide.ts). The joints turn the short way. The body as a whole goes the way
// of a screw, the one turn about one axis, with a shift along it, that takes one place to the other: a figure lying down
// turns about its feet, one going into a handstand about its hips, without a rule for either. It is kept off the floor.
import * as THREE from "three";
import { rest, run } from "./glide";
import type { Vec3 } from "./meta";
import type { Rig } from "./rig";

/** A figure as it stands: the local rotation of every joint, in the order of the rig, and its root's translation. */
export interface Posed {
  turns: THREE.Quaternion[];
  root: Vec3;
}

type World = ReturnType<Rig["world"]>;

const SHORT = 0.36; // seconds the smallest change takes
const LONGER = 0.24; // and as much more for each metre that some joint of the body has to go
const LONG = 0.95; // and never longer than this
const FASTEST = 4; // times its own size that a speed may add to a turn, so that a limb never swings far past its goal
const SOFT = 0.012; // metres a body sinks into the floor on its way before that holds it whole
const TURNED = Math.PI * 0.97; // a turn about as far as this could go either way
const SAME = 1e-4; // metres or radians by which two poses are still one

const _q = new THREE.Quaternion();
const _v = new THREE.Vector3();

/** A turn as its axis times its angle, the short way. */
function vectorOf(q: THREE.Quaternion): THREE.Vector3 {
  const sign = q.w < 0 ? -1 : 1;
  const sine = Math.hypot(q.x, q.y, q.z);
  const by = sine < 1e-9 ? 2 : (2 * Math.atan2(sine, Math.abs(q.w))) / sine;
  return new THREE.Vector3(q.x, q.y, q.z).multiplyScalar(sign * by);
}

function turnOf(vector: THREE.Vector3, out = new THREE.Quaternion()): THREE.Quaternion {
  const angle = vector.length();
  return angle < 1e-9 ? out.identity() : out.setFromAxisAngle(_v.copy(vector).divideScalar(angle), angle);
}

/** What a turn by `w` does to a shift that goes on while it turns, and back. */
function shifted(w: THREE.Vector3, v: THREE.Vector3, back = false): THREE.Vector3 {
  const angle = w.length();
  if (angle < 1e-6) return v.clone();
  const [a, b] = back
    ? [-0.5, (1 - (angle * Math.sin(angle)) / (2 * (1 - Math.cos(angle)))) / angle ** 2]
    : [(1 - Math.cos(angle)) / angle ** 2, (angle - Math.sin(angle)) / angle ** 3];
  const once = w.clone().cross(v);
  return v.clone().addScaledVector(once, a).addScaledVector(w.clone().cross(once), b);
}

/** The screw that takes the place `to` of a body back to `from`: a turn and the shift that goes with it. */
function screwOf(from: Posed, to: Posed): { turn: THREE.Vector3; shift: THREE.Vector3 } {
  const back = from.turns[0].clone().multiply(_q.copy(to.turns[0]).invert());
  const turn = vectorOf(back);
  // half a turn goes either way: the body goes over forwards, as people do
  if (turn.length() > TURNED && turn.x > 0) turn.multiplyScalar(1 - (2 * Math.PI) / turn.length());
  const moved = new THREE.Vector3(...from.root).sub(new THREE.Vector3(...to.root).applyQuaternion(back));
  return { turn, shift: shifted(turn, moved, true) };
}

/** The speed of a turn or shift that is `left` and `was` left a `step` before: no more than takes it a little too far. */
function speedOf(left: THREE.Vector3, was: THREE.Vector3, step: number, seconds: number): THREE.Vector3 {
  const speed = left.clone().sub(was).divideScalar(step);
  const most = (FASTEST * left.length()) / seconds;
  return speed.length() > most ? speed.setLength(most) : speed;
}

/** A turn named the same way round as another one close to it, where both are about half a turn. */
const alike = (turn: THREE.Vector3, to: THREE.Vector3) =>
  turn.dot(to) < 0 && turn.length() + to.length() > Math.PI
    ? turn.clone().multiplyScalar(1 - (2 * Math.PI) / turn.length())
    : turn;

/** What a passage needs to know of the figure that takes it. */
export interface Walker {
  rig: Rig;
  /** How high the lowest point of the figure is, its joints at `world`. */
  lowest(world: World): number;
}

export class Passage {
  /** How long it takes. */
  readonly seconds: number;
  /** Both ends are one pose: there is nothing to draw on the way. */
  readonly still: boolean;
  readonly #walker: Walker;
  readonly #left: (THREE.Vector3 | null)[]; // by joint: the turn that is missing; null for one that follows others
  readonly #speed: (THREE.Vector3 | null)[];
  readonly #body: ReturnType<typeof screwOf>;
  readonly #drift: ReturnType<typeof screwOf>;
  readonly #floor: [from: number, to: number]; // how far below the floor each end may reach, as it does by itself

  /**
   * From `from` to `to`. `before`: how the figure stood `step` seconds before `from`, where it was moving. `seconds`:
   * how long it takes; without, as long as the way asks for.
   */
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
      rig.joints.map((j, i) =>
        i === 0 || j.ease || j.keeps !== undefined
          ? null
          : vectorOf(posed.turns[i].clone().multiply(_q.copy(to.turns[i]).invert())),
      );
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

  /** How the figure is drawn `t` seconds on, on the way to `to` as that is by then: a clip chosen may play already. */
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
    rig.settled(turns); // the joints between others, and those that keep a joint's way
    const root = new THREE.Vector3(...to.root).applyQuaternion(q).add(shift);
    // held by the floor, softly at first; as deep in it at either end as the pose there is by itself
    const floor = this.#floor[0] * part + this.#floor[1] * (1 - part);
    const under = floor - this.#walker.lowest(rig.world(turns, root.toArray() as Vec3));
    const soft = SOFT * 4 * part * (1 - part);
    if (under > soft) root.y += under - soft / 2;
    else if (under > 0) root.y += under ** 2 / (2 * soft);
    return { turns, root: root.toArray() as Vec3 };
  }
}
