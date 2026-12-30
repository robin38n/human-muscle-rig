import type { WorkSpec } from "./meta";

const ACTIVE = [
  [0.815, 1.055, 0.162, 0.063],
  [0.433, 0.717, -0.03, 0.2],
  [0.1, 1, 0.354, 0],
];
const [SHORT, LONG] = [0.4, 1.8];
const [SIZE, STEEP, SHIFT, LEVEL] = [-0.3211, -8.149, -0.374, 0.8825];

export function byLength(length: number): number {
  const l = Math.min(Math.max(length, SHORT), LONG);
  return ACTIVE.reduce((sum, [top, at, wide, wider]) => {
    return sum + top * Math.exp(-(((l - at) / (wide + wider * l)) ** 2) / 2);
  }, 0);
}

export const bySpeed = (speed: number) => SIZE * Math.asinh(STEEP * speed + SHIFT) + LEVEL;

export class Fibres {
  readonly #table: WorkSpec;
  readonly #newtons: number[];

  constructor(table: WorkSpec, lines: { newtons: number }[]) {
    this.#table = table;
    this.#newtons = lines.map(({ newtons }, k) => newtons * table.fibres[k >> 1].strength);
  }

  force(lengths: Float64Array, pace?: Float64Array): Float64Array {
    const { fibres, least, fastest } = this.#table;
    return lengths.map((length, k) => {
      const { fibre, best, reach } = fibres[k >> 1];
      let share = best !== undefined && reach !== undefined ? byLength(1 + (length - best) / reach) : 1;
      if (pace && fibre !== undefined) share *= bySpeed(pace[k] / (fastest * fibre));
      return this.#newtons[k] * Math.max(share, least);
    });
  }
}
