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

  it("match German names typed without their accents, and ß as ss", () => {
    expect(matches("ruckenlage", "Rückenlage")).toBe(true);
    expect(matches("gesass", "Gesäß")).toBe(true);
    expect(matches("Gesäß", "gesass")).toBe(true);
  });

  it("keep what the filter leaves, by the shown name or the key's own, and drop origins left empty", () => {
    const names: Record<string, string> = { stand: "Standing", plank: "Plank", squat_bottom: "Squat, bottom" };
    const kept = listed(origins, "poses", "reach", (key) => names[key] ?? key);
    expect(kept).toEqual([{ id: "library/one.json", keys: origins[0].poses }]);
    expect(listed(origins, "poses", "standing", (key) => names[key] ?? key)).toEqual([
      { id: "examples", keys: ["stand"] },
    ]);
  });

  it("show the examples with a library's files among them by the names shown, whatever file each is from", () => {
    const shownAs: Record<string, string> = {
      "library/one.json/arm_reach": "Reach",
      "library/two.json/side_sit": "Side sit",
      stand: "On both feet",
      plank: "Plank",
    };
    const mixed = { ...origin("examples", Object.keys(shownAs)), mixed: true };
    const name = (key: string) => shownAs[key];
    const keys = ["stand", "plank", "library/one.json/arm_reach", "library/two.json/side_sit"];
    expect(listed([mixed], "poses", "", name)).toEqual([{ id: "examples", keys }]);
    expect(shelved([mixed], "poses", "", name).keysOf(mixed)).toEqual(keys);
    expect(shelved([mixed], "poses", "s", name).keysOf(mixed)).toEqual([keys[0], keys[3]]);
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
    expect(stepTo(groups, "library/one.json/back_reach", 1)).toBe("library/two.json/side_sit");
    expect(stepTo(groups, "library/two.json/side_sit", -1)).toBe("library/one.json/back_reach");
    expect(stepTo(groups, "squat_bottom", 1)).toBeNull();
    expect(stepTo(groups, "library/one.json/arm_reach", -1)).toBeNull();
    expect(stepTo([], null, 1)).toBeNull();
  });

  it("step from what the list does not hold to its first entry, or back to its last", () => {
    expect(stepTo(groups, null, 1)).toBe("library/one.json/arm_reach");
    expect(stepTo(groups, "making/my_clip", -1)).toBe("squat_bottom");
  });
});
