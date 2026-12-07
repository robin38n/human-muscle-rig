import { describe, expect, it } from "vitest";

// The measure of the skinning check (tools/skin-deviation.mjs): a compressed file's rigid shift apart from what is left.
const { measure, measureFrame, passes } = await import(new URL("../../tools/skin-deviation.mjs", import.meta.url).href);

const TOLERANCE = 0.0005; // metres, the skin's own
const mm = (v: number) => v / 1000;
type Vec = [number, number, number];

// a made-up skinned figure: its reference points on a grid, and the skinned ones moved by `move(i)`
const reference: Vec[] = Array.from({ length: 200 }, (_, i) => [(i % 10) * 0.1, Math.floor(i / 10) * 0.05, 1.5]);
const skinned = (move: (i: number) => Vec): Vec[] =>
  reference.map((p, i) => {
    const d = move(i);
    return [p[0] + d[0], p[1] + d[1], p[2] + d[2]];
  });
const judge = (got: Vec[], compressed = true) => {
  const m = measure(reference, got);
  return { ...m, ok: passes(m, TOLERANCE, compressed) };
};

describe("the skinning check of a compressed file", () => {
  it("passes a rigid shift of the whole figure of 0.8 mm", () => {
    const r = judge(skinned(() => [mm(0.8), 0, 0]));
    expect(r.shift).toBeCloseTo(mm(0.8), 9);
    expect(r.left).toBeCloseTo(0, 9);
    expect(r.ok).toBe(true);
  });

  it("fails a deformation of 0.6 mm", () => {
    const r = judge(skinned((i) => [i % 2 ? mm(0.6) : -mm(0.6), 0, 0]));
    expect(r.shift).toBeCloseTo(0, 9);
    expect(r.left).toBeCloseTo(mm(0.6), 9);
    expect(r.ok).toBe(false);
  });

  it("fails a rigid shift of 1.2 mm", () => {
    const r = judge(skinned(() => [0, mm(1.2), 0]));
    expect(r.shift).toBeCloseTo(mm(1.2), 9);
    expect(r.ok).toBe(false);
  });

  it("takes the shift out of a deformation beside it: 0.8 mm shifted, 0.3 mm deformed passes", () => {
    const r = judge(skinned((i) => [mm(0.8) + (i % 2 ? mm(0.3) : -mm(0.3)), 0, 0]));
    expect(r.max).toBeCloseTo(mm(1.1), 9);
    expect(r.shift).toBeCloseTo(mm(0.8), 9);
    expect(r.left).toBeCloseTo(mm(0.3), 9);
    expect(r.ok).toBe(true);
  });

  it("finds the shift of a file whose vertices are reordered", () => {
    const got = skinned(() => [mm(0.8), 0, 0]).reverse();
    const m = measure(reference, got, true);
    expect(m.shift).toBeCloseTo(mm(0.8), 9);
    expect(m.left).toBeCloseTo(0, 9);
  });

  it("does not count the shift as deformation where a vertex of another structure lies nearer than the vertex's own", () => {
    const got = [
      ...skinned(() => [mm(0.8), 0, 0]),
      [reference[0][0] + mm(0.1), reference[0][1], reference[0][2]] as Vec,
    ];
    const m = measure(reference, got, true);
    expect(m.shift).toBeCloseTo(mm(0.8), 4);
    expect(m.left).toBeLessThan(mm(0.01));
    expect(passes(m, TOLERANCE, true)).toBe(true);
  });

  it("counts a layer moved against the others as deformation: two layers moved 0.6 mm apart each way fail", () => {
    const layers = [
      { reference, got: skinned(() => [mm(0.6), 0, 0]).reverse() },
      { reference, got: skinned(() => [-mm(0.6), 0, 0]).reverse() },
    ];
    for (const m of measureFrame(layers, true)) {
      expect(m.shift).toBeCloseTo(0, 9);
      expect(m.left).toBeCloseTo(mm(0.6), 9);
      expect(passes(m, TOLERANCE, true)).toBe(false);
    }
    // each layer alone passes, as a shift
    for (const l of layers) expect(passes(measure(l.reference, l.got, true), TOLERANCE, true)).toBe(true);
  });

  it("takes all layers moved alike as the figure's shift: 0.8 mm passes", () => {
    const layers = [0, 1].map(() => ({ reference, got: skinned(() => [0, 0, mm(0.8)]).reverse() }));
    for (const m of measureFrame(layers, true)) {
      expect(m.shift).toBeCloseTo(mm(0.8), 9);
      expect(m.left).toBeCloseTo(0, 9);
      expect(passes(m, TOLERANCE, true)).toBe(true);
    }
  });
});

describe("the skinning check of an uncompressed file", () => {
  it("keeps its limit: a rigid shift of 0.8 mm fails", () => {
    expect(
      judge(
        skinned(() => [mm(0.8), 0, 0]),
        false,
      ).ok,
    ).toBe(false);
  });

  it("passes a deviation of 0.4 mm", () => {
    expect(
      judge(
        skinned((i) => [i % 2 ? mm(0.4) : -mm(0.4), 0, 0]),
        false,
      ).ok,
    ).toBe(true);
  });
});
