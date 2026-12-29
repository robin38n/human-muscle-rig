import * as THREE from "three";
import type { Sight } from "./sight";

export const rest = (s: number) => (s >= 1 ? 0 : 1 - s * s * s * (10 - s * (15 - 6 * s)));

export const run = (s: number) => (s >= 1 ? 0 : s * (1 - s * s * (6 - s * (8 - 3 * s))));

type Change = { azimuth: number; elevation: number; zoom: number; target: THREE.Vector3 };

const STEP = 1e-3;
const FLAT = 1e-3;

const short = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));

const between = (from: Sight, to: Sight): Change => ({
  azimuth: short(from.azimuth - to.azimuth),
  elevation: from.elevation - to.elevation,
  zoom: Math.log(from.span / to.span),
  target: from.target.clone().sub(to.target),
});

export class Glide {
  readonly seconds: number;
  readonly #left: Change;
  readonly #speed: Change;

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

  at(t: number, to: Sight): Sight {
    const s = t / this.seconds;
    if (s >= 1) return to;
    const [left, speed] = [this.#left, this.#speed];
    const [part, push] = [rest(s), run(s) * this.seconds];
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

  before(t: number, to: Sight): Sight {
    return this.at(t - STEP, to);
  }
}
