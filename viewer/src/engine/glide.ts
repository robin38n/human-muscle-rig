// How what is shown gets to what was chosen without a jump: the choice counts at once, and what is still missing of it
// goes away over a moment, from the speed it had when the choice came. So nothing waits for a movement to end, and a
// choice during one bends its way instead of starting another. After D. Bollo, "Inertialization: High-Performance
// Animation Transitions in 'Gears of War'" (GDC 2018), with the course of a person's own reach (T. Flash and N. Hogan,
// "The coordination of arm movements", J. Neuroscience 5, 1985): it leaves and arrives without a jolt.
import * as THREE from "three";
import type { Sight } from "./sight";

/** What is left at the share `s` of the way of a distance that stood still when it began. */
export const rest = (s: number) => (s >= 1 ? 0 : 1 - s * s * s * (10 - s * (15 - 6 * s)));

/** What a speed at the start adds to it, for each unit it would cover over the whole way. */
export const run = (s: number) => (s >= 1 ? 0 : s * (1 - s * s * (6 - s * (8 - 3 * s))));

/** The numbers that change as a sight goes to another: turned by, and the logarithm of the span. */
type Change = { azimuth: number; elevation: number; zoom: number; target: THREE.Vector3 };

const STEP = 1e-3; // seconds over which a speed is measured
const FLAT = 1e-3; // a zoom by less leaves the way of the target to itself

/** An angle as the short way round: from half a turn back to half a turn on. */
const short = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));

const between = (from: Sight, to: Sight): Change => ({
  azimuth: short(from.azimuth - to.azimuth),
  elevation: from.elevation - to.elevation,
  zoom: Math.log(from.span / to.span),
  target: from.target.clone().sub(to.target),
});

/** The way from one sight to another. The one it goes to may itself be moved meanwhile: the way goes along with it. */
export class Glide {
  readonly seconds: number;
  readonly #left: Change;
  readonly #speed: Change;

  /** `before`: the sight as it was `STEP` seconds before `from`, where it was moving (`Glide.before`). */
  constructor(from: Sight, to: Sight, seconds: number, before: Sight | null = null) {
    this.seconds = seconds;
    this.#left = between(from, to);
    const was = before ? between(before, to) : this.#left;
    const { azimuth, elevation, zoom, target } = this.#left;
    this.#speed = {
      azimuth: short(azimuth - was.azimuth) / STEP,
      elevation: (elevation - was.elevation) / STEP,
      zoom: (zoom - was.zoom) / STEP,
      target: target.clone().sub(was.target).divideScalar(STEP),
    };
  }

  /** The sight `t` seconds on, on the way to `to` as it is by then. */
  at(t: number, to: Sight): Sight {
    const s = t / this.seconds;
    if (s >= 1) return to;
    const [left, speed] = [this.#left, this.#speed];
    const [part, push] = [rest(s), run(s) * this.seconds];
    // what a zoom goes to stays in the picture: the target keeps pace with the span, not with the time
    const way = Math.abs(left.zoom) < FLAT ? part : Math.expm1(left.zoom * part) / Math.expm1(left.zoom);
    return {
      target: to.target.clone().addScaledVector(left.target, way).addScaledVector(speed.target, push),
      azimuth: to.azimuth + left.azimuth * part + speed.azimuth * push,
      elevation: THREE.MathUtils.clamp(
        to.elevation + left.elevation * part + speed.elevation * push,
        -Math.PI / 2,
        Math.PI / 2,
      ),
      span: to.span * Math.exp(left.zoom * part + speed.zoom * push),
    };
  }

  /** The sight just before `t`, for the glide that takes over there; before its start, as it was moving then. */
  before(t: number, to: Sight): Sight {
    return this.at(t - STEP, to);
  }
}
