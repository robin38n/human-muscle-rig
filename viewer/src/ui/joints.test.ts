import { describe, expect, it } from "vitest";
import type { Handle } from "../engine/solver";
import { HANDLE_COLORS, cmRange, handleColor, jointRows, moved, placeText, toCm } from "./joints";

// Colour vision as 3×3 matrices on linear RGB: full, and without red or green cones (Machado et al. 2009).
const VISION = {
  full: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  protanopia: [
    [0.152286, 1.052583, -0.204868],
    [0.114503, 0.786281, 0.099216],
    [-0.003882, -0.048116, 1.051998],
  ],
  deuteranopia: [
    [0.367322, 0.860646, -0.227968],
    [0.280085, 0.672501, 0.047413],
    [-0.01182, 0.04294, 0.968881],
  ],
};

const linear = (hex: string) =>
  [1, 3, 5]
    .map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));

function oklab([r, g, b]: number[]) {
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** Distance in OKLab as the given vision sees the two colours; about 0.02 is just noticeable. */
function distance(a: string, b: string, vision: number[][]) {
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const seen = (hex: string) => {
    const [r, g, b] = linear(hex);
    return oklab(vision.map((row) => clamp(row[0] * r + row[1] * g + row[2] * b)));
  };
  const [p, q] = [seen(a), seen(b)];
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

describe("handle colours", () => {
  const ACCENT = "#d63026"; // --accent in app.css: the highlight on the figure
  const kinds = Object.entries(HANDLE_COLORS);

  it.each(Object.entries(VISION))("differ from each other and from the highlight with %s", (_, vision) => {
    for (const [i, [kind, color]] of kinds.entries()) {
      expect(distance(color, ACCENT, vision), `${kind} and the highlight`).toBeGreaterThan(0.1);
      for (const [other, otherColor] of kinds.slice(i + 1)) {
        expect(distance(color, otherColor, vision), `${kind} and ${other}`).toBeGreaterThan(0.1);
      }
    }
  });

  it("gives the trunk one colour and every other part its own", () => {
    expect(new Set(["head", "neck", "chest", "pelvis"].map(handleColor)).size).toBe(1);
    expect(new Set(["shoulder", "elbow", "wrist", "hip", "knee", "ankle", "toes"].map(handleColor)).size).toBe(7);
  });
});

describe("the words for a position", () => {
  it("gives the height in whole centimetres", () => {
    expect(placeText("en", "height", 0.8893)).toBe("89 cm");
    expect(placeText("de", "height", 1.652)).toBe("165 cm");
    expect(placeText("en", "height", -0.031)).toBe("−3 cm");
    expect(placeText("en", "height", -0.004)).toBe("0 cm");
  });

  it("names the side of the midline instead of a sign", () => {
    expect(placeText("en", "side", -0.178)).toBe("18 cm right");
    expect(placeText("en", "side", 0.17)).toBe("17 cm left");
    expect(placeText("de", "side", -0.178)).toBe("18 cm rechts");
    expect(placeText("de", "side", 0.17)).toBe("17 cm links");
    expect(placeText("en", "side", -0.004)).toBe("0 cm");
  });

  it("says whether a point is before or behind the pelvis", () => {
    expect(placeText("en", "front", 0.131)).toBe("13 cm forward");
    expect(placeText("en", "front", -0.26)).toBe("26 cm back");
    expect(placeText("de", "front", 0.131)).toBe("13 cm nach vorn");
    expect(placeText("de", "front", -0.26)).toBe("26 cm nach hinten");
    expect(placeText("de", "front", 0.002)).toBe("0 cm");
  });

  it("offers the way back only where the position reads differently", () => {
    expect(moved(1.16, 0.889)).toBe(true);
    expect(moved(0.887, 0.889)).toBe(false); // the same centimetre
    expect(moved(0.8853, 0.8846)).toBe(false); // put back; the centimetre rounds the other way
    expect(moved(0.896, 0.889)).toBe(true);
    expect(moved(-0.178, 0.178)).toBe(true);
  });

  it("counts a slider in whole centimetres that leave nothing of its range out", () => {
    expect(cmRange([0.8683, 1.9127])).toEqual([86, 192]);
    expect(cmRange([-0.6891, 0.36])).toEqual([-69, 36]);
    expect(cmRange([0, 0.5])).toEqual([0, 50]);
    expect(toCm(0.8893)).toBe(89);
    expect(Object.is(toCm(-0.001), 0)).toBe(true);
  });
});

describe("jointRows", () => {
  const handle = (id: string, part: string, side?: "r" | "l", drag = 1): Handle => ({
    id,
    part,
    side,
    joint: id,
    drag: Array.from({ length: drag }, () => ({ joint: id, dof: "flexion" })),
    box: [],
    grip: [],
  });

  it("lists a part once with both of its sides, and marks the ones that only turn", () => {
    const rows = jointRows([handle("head", "head"), handle("hip_r", "hip", "r", 0), handle("hip_l", "hip", "l", 0)]);
    expect(rows.map((r) => r.part)).toEqual(["head", "hip"]);
    expect(rows[0]).toMatchObject({ pivot: false, mid: { id: "head" } });
    expect(rows[1]).toMatchObject({ pivot: true, right: { id: "hip_r" }, left: { id: "hip_l" } });
  });
});
