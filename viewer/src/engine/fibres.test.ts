import { describe, expect, it } from "vitest";
import { Fibres, byLength, bySpeed } from "./fibres";
import type { WorkSpec } from "./meta";

describe("fibres", () => {
  it("pull hardest at their best length", () => {
    const found = [0.5, 0.6, 0.7, 0.8, 1, 1.2, 1.4, 1.6].map(byLength);
    [0.05, 0.3, 0.68, 0.84, 1, 0.79, 0.38, 0.12].forEach((share, k) => expect(found[k]).toBeCloseTo(share, 1));
  });

  it("keep the least share of their force, and all of it where none are given", () => {
    const own = [{ strength: 2, fibre: 0.05, best: 0.3, reach: 0.1 }, { strength: 1 }];
    const table = { fibres: own, least: 0.3, fastest: 10 } as WorkSpec;
    const fibres = new Fibres(
      table,
      [100, 100, 50, 50].map((newtons) => ({ newtons })),
    );
    const [best, slack, one, other] = fibres.force(Float64Array.of(0.3, 0.1, 0.3, 0.1));
    expect(best).toBeCloseTo(200, 0);
    expect(slack).toBeCloseTo(60, 6);
    expect([one, other]).toEqual([50, 50]);
    const lifting = fibres.force(Float64Array.of(0.3, 0.3, 0.3, 0.3), Float64Array.of(-0.05, 0.05, -0.05, 0.05));
    [149, 241, 50, 50].forEach((newtons, k) => expect(lifting[k]).toBeCloseTo(newtons, -1));
  });

  it("lose force as they shorten faster and gain as they give way", () => {
    [-1, -0.1, 0, 0.1].map(bySpeed).forEach((share, k) => expect(share).toBeCloseTo([0, 0.745, 1, 1.206][k], 2));
  });
});
