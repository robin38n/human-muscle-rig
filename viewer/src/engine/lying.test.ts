import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { hull2, rolled, tipOver } from "./lying";

describe("what a lying figure rests on", () => {
  it("leaves a figure as it is that is balanced over one or two points, as the pipeline does", () => {
    const above = [0.5, 1, 0.5, -0.5, 1, 0.5, 0, 1, -0.5];
    for (const touching of [
      [0, 0, 0],
      [0, 0, -0.25, 0, 0, 0.5],
    ])
      for (const off of [0, 1e-17]) {
        const { R, T } = rolled(Float64Array.from([...touching, ...above]), new THREE.Vector3(off, 0.45, 0), 0);
        expect([R.elements, T.toArray()]).toEqual([new THREE.Matrix3().elements, [0, 0, 0]]);
      }
  });

  it("finds the hull of what touches and where a figure tips over it, as the pipeline does", () => {
    const corners = hull2([
      [1, 1],
      [0, 0],
      [1, 0],
      [0, 1],
      [0.5, 0.5],
      [0, 0],
    ]);
    expect(corners).toEqual([
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ]);
    expect(tipOver(corners, [0.5, 0.5])).toBeNull();
    const edge = tipOver(corners, [0.5, -1])!;
    expect(edge.at).toEqual([0.5, 0]);
    expect(Math.abs(edge.along![0])).toBe(1);
    expect(tipOver(corners, [2, -1])).toEqual({ at: [1, 0], along: null });
    const line = hull2([
      [0, 0],
      [2, 0],
      [1, 0],
    ]);
    expect(line).toEqual([
      [0, 0],
      [2, 0],
    ]);
    expect(tipOver(line, [1.5, 1])!.at).toEqual([1.5, 0]);
    expect(tipOver(hull2([[0.3, 0.4]]), [1, 1])).toEqual({ at: [0.3, 0.4], along: null });
  });
});
