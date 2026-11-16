import { describe, expect, it } from "vitest";
import { differs, restore } from "./solver";

// The reference of every reset in the Joints tab: the angles the editing started from.
describe("the way back to where the editing started", () => {
  const base = { hand_r: { flexion: 12.34, deviation: -5 }, radius_r: { supination: -75 } };
  const flexion = { joint: "hand_r", dof: "flexion" };
  const deviation = { joint: "hand_r", dof: "deviation" };
  const twist = { joint: "forearm_r", dof: "flexion" }; // not in the base: zero there

  it("tells a rotation that was changed from one that was not", () => {
    const now = { hand_r: { flexion: 40, deviation: -5 }, radius_r: { supination: -75 } };
    expect(differs(now, base, [flexion])).toBe(true);
    expect(differs(now, base, [deviation])).toBe(false);
    expect(differs(now, base, [deviation, flexion])).toBe(true);
    expect(differs(base, base, [flexion, deviation, twist])).toBe(false);
  });

  it("takes a rotation neither pose names as zero", () => {
    expect(differs({}, base, [twist])).toBe(false);
    expect(differs({ forearm_r: { flexion: 0 } }, base, [twist])).toBe(false);
    expect(differs({ forearm_r: { flexion: 3 } }, base, [twist])).toBe(true);
    expect(differs({}, base, [flexion])).toBe(true);
  });

  it("puts back the rotations asked for and no others", () => {
    const now = { hand_r: { flexion: 40, deviation: 20 }, forearm_r: { flexion: 90 }, thumb_01_r: { flexion: 30 } };
    const back = restore(now, base, [flexion, twist]);
    expect(back).toEqual({
      hand_r: { flexion: 12.34, deviation: 20 },
      forearm_r: { flexion: 0 },
      thumb_01_r: { flexion: 30 },
    });
    expect(differs(back, base, [flexion, twist])).toBe(false);
    expect(now.hand_r.flexion).toBe(40); // the pose given stays as it was
  });

  it("puts back a rotation of a joint the pose does not name yet", () => {
    expect(restore({}, base, [{ joint: "radius_r", dof: "supination" }])).toEqual({ radius_r: { supination: -75 } });
  });
});
