import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Handle } from "../engine/solver";
import { VISION, distance } from "../vision";
import { TABLES } from "../i18n";
import { HANDLE_COLORS, STARTS, cmRange, handleColor, jointRows, moved, nearest, placeText, toCm } from "./joints";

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

describe("the starting points", () => {
  const built = new URL("../../../unreleased/dist/human-muscle-rig.json", import.meta.url);
  const shipped = existsSync(built) ? JSON.parse(readFileSync(built, "utf8")) : null;

  it("are named in both languages, in the order of the list", () => {
    expect(Object.keys(TABLES.STARTS)).toEqual(STARTS);
  });

  it.skipIf(!shipped)("are poses of the metadata", () => {
    expect(STARTS.filter((pose) => !shipped.poses[pose])).toEqual([]);
  });
});

it("takes the handle nearest to a finger, which covers several", () => {
  const at: Record<string, [number, number]> = { shoulder: [100, 100], neck: [120, 90], elbow: [95, 140] };
  expect(nearest(at, 112, 94)).toBe("neck");
  expect(nearest(at, 98, 118)).toBe("shoulder");
  expect(nearest({}, 0, 0)).toBeUndefined();
});
