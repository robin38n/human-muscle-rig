import { describe, expect, it } from "vitest";
import type { Origin } from "../state/files";
import { listed, matches, shelved, stepTo } from "./lists";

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

  it("show the open file, the library's files and the examples apart, each with the keys the filter leaves", () => {
    const all = [origin("file", ["mine"]), ...origins];
    const whole = shelved(all, "poses", "", (key) => key);
    expect([whole.file?.id, whole.shelves.map((o) => o.id), whole.examples?.id, whole.total]).toEqual([
      "file",
      ["library/one.json", "library/two.json"],
      "examples",
      7,
    ]);
    expect(whole.keysOf(origins[2])).toEqual(origins[2].poses);
    const reach = shelved(all, "poses", "reach", (key) => key);
    expect([reach.shown.map((o) => o.id), reach.file, reach.examples, reach.total]).toEqual([
      ["library/one.json"],
      undefined,
      undefined,
      7,
    ]);
    expect(reach.keysOf(origins[1])).toEqual([]);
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
