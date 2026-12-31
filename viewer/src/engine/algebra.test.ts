import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { boundedStep, lstsq, pinvSym } from "./algebra";
import { toTarget } from "./holds";

describe("algebra", () => {
  it("solves the remaining axes after the middle one hits a bound", () => {
    const J = [
      [1, 1, 0],
      [0, 2, 1],
    ];
    const parts = new Map();
    for (const sign of [1, -1]) {
      const step = boundedStep(J, [-3 * sign, -7 * sign], [0, 0, 0], [-9, -1, -9], [9, 1, 9], parts);
      expect(step).toEqual([2 * sign, sign, 5 * sign]);
    }
  });

  it("drops the directions a symmetric matrix does not fix", () => {
    const n = new THREE.Vector3(0.6, 0.8, 0);
    const inverse = pinvSym(toTarget("plane", new THREE.Vector3(), n).fixes.map((v) => 4 * v));
    const expected = [0.36, 0.48, 0, 0.48, 0.64, 0, 0, 0, 0].map((v) => v / 4);
    inverse.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 12));
  });

  it("takes the shortest least-squares solution", () => {
    const x = lstsq(
      [
        [1, 0, 0],
        [0, 2, 0],
        [1, 0, 0],
      ],
      [1, 4, 3],
    );
    expect(x[0]).toBeCloseTo(2, 12);
    expect(x[1]).toBeCloseTo(2, 12);
    expect(x[2]).toBe(0);
  });

  it("drops what counts for less than the cut", () => {
    const rows = [
      [1, 0, 0],
      [0, 1e-4, 0],
    ];
    expect(lstsq(rows, [1, 1])[1]).toBeCloseTo(1e4, 6);
    expect(lstsq(rows, [1, 1], 1e-3)).toEqual([1, 0, 0]);
  });
});
