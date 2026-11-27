import { describe, expect, it } from "vitest";
import type { Origin } from "../state.svelte";
import { listed, matches, stepTo } from "./lists";

const origin = (id: string, poses: string[]): Origin => ({ id, name: id, problem: "", poses, clips: [], hung: [] });
const origins = [
  origin("library/one.json", ["library/one.json/arm_reach", "library/one.json/back_reach"]),
  origin("library/two.json", ["library/two.json/side_sit"]),
  origin("examples", ["stand", "plank", "squat_bottom"]),
];
const groups = listed(origins, "poses", "", (key) => key);

describe("the lists of poses and moves", () => {
  it("match every word typed, in any case, with _ read as a space", () => {
    expect(matches("arm REA", "Arm reach")).toBe(true);
    expect(matches("reach arm", "arm_reach")).toBe(true);
    expect(matches("back", "Arm reach")).toBe(false);
    expect(matches("  ", "anything")).toBe(true);
  });

  it("keep what the filter leaves, by the shown name or the key's own, and drop origins left empty", () => {
    const names: Record<string, string> = { stand: "Standing", plank: "Plank", squat_bottom: "Squat, bottom" };
    const kept = listed(origins, "poses", "reach", (key) => names[key] ?? key);
    expect(kept).toEqual([{ id: "library/one.json", keys: origins[0].poses }]);
    expect(listed(origins, "poses", "standing", (key) => names[key] ?? key)).toEqual([
      { id: "examples", keys: ["stand"] },
    ]);
  });

  it("step to the next and previous entry across origins, and stop at the ends", () => {
    expect(stepTo(groups, "library/one.json/back_reach", { by: 1 })).toBe("library/two.json/side_sit");
    expect(stepTo(groups, "library/two.json/side_sit", { by: -1 })).toBe("library/one.json/back_reach");
    expect(stepTo(groups, "squat_bottom", { by: 1 })).toBeNull();
    expect(stepTo(groups, "library/one.json/arm_reach", { by: -1 })).toBeNull();
  });

  it("step from what the list does not hold to its first entry, or back to its last", () => {
    expect(stepTo(groups, null, { by: 1 })).toBe("library/one.json/arm_reach");
    expect(stepTo(groups, "making/my_clip", { by: -1 })).toBe("squat_bottom");
  });

  it("step by origin: on to the next one's first entry; back to the first of its own, then the one before", () => {
    expect(stepTo(groups, "library/one.json/back_reach", { group: 1 })).toBe("library/two.json/side_sit");
    expect(stepTo(groups, "plank", { group: -1 })).toBe("stand");
    expect(stepTo(groups, "stand", { group: -1 })).toBe("library/two.json/side_sit");
    expect(stepTo(groups, "plank", { group: 1 })).toBeNull();
    expect(stepTo(groups, null, { group: -1 })).toBe("stand");
  });

  it("go to the ends", () => {
    expect(stepTo(groups, "plank", { to: "first" })).toBe("library/one.json/arm_reach");
    expect(stepTo(groups, "plank", { to: "last" })).toBe("squat_bottom");
    expect(stepTo(groups, "squat_bottom", { to: "last" })).toBeNull();
    expect(stepTo([], null, { by: 1 })).toBeNull();
  });
});
