import { describe, expect, it } from "vitest";
import type { Meta, Patch, Structure } from "./engine/meta";
import {
  chipLabels,
  chips,
  fold,
  groupNames,
  groupViews,
  litState,
  newestFirst,
  pairRows,
  paintedCells,
  patchPick,
  search,
  searchResults,
  sections,
  shownOn,
  structureName,
  surfaceCells,
  toggleCells,
} from "./selection";

const meta = {
  layers: [
    { id: "muscles", index: 0, cells: [10, 19], defaultColor: [150, 152, 158] },
    { id: "bones", index: 1, cells: [0, 9], defaultColor: [233, 226, 205] },
    { id: "shell", index: 3, cells: [20, 21], defaultColor: [160, 160, 160] },
  ],
  structures: [
    {
      id: "femur_r",
      cell: 0,
      layer: "bones",
      side: "right",
      names: { en: "Femur", de: "Oberschenkelknochen", la: "Femur" },
    },
    { id: "multifidus_r", cell: 10, layer: "muscles", side: "right", names: { en: "Multifidus" }, surface: ["tlf"] },
    { id: "tlf", cell: 11, layer: "muscles", side: "midline", names: { en: "Thoracolumbar fascia" } },
    {
      id: "gluteus_r",
      cell: 12,
      layer: "muscles",
      side: "right",
      names: { en: "Gluteus maximus", de: "Großer Gesäßmuskel" },
    },
  ],
  groups: [
    { id: "back", names: { en: "Back", de: "Rücken" }, structures: ["multifidus_r", "tlf", "missing"], region: "core" },
    { id: "glutes", names: { en: "Glutes", de: "Gesäß" }, structures: ["gluteus_r"], region: "lower_body" },
    { id: "legs", names: { en: "Leg bones" }, structures: ["femur_r"], region: "lower_body" },
  ],
} as unknown as Meta;
const views = groupViews(meta);

describe("shownOn", () => {
  it("leaves out the head that is not chosen", () => {
    const face = { files: {}, layers: [], replaces: ["tlf"] }; // as if the fascia were the smooth head
    const structures = meta.structures.map((s) => (s.id === "gluteus_r" ? { ...s, part: "face_muscles" } : s));
    const withFace = { ...meta, face, structures } as unknown as Meta;
    const heads = (["face", "cropped", "plain"] as const).map((head) => shownOn(withFace, "full", head));
    expect(heads.map((shown) => shown.has("tlf"))).toEqual([false, false, true]);
    expect(heads.map((shown) => shown.has("gluteus_r"))).toEqual([true, true, false]);
    expect([...shownOn(meta, "full", "plain")]).toEqual([...shownOn(meta, "full")]); // files without a face
  });
});

describe("toggleCells", () => {
  it("switches all on unless all are on already", () => {
    expect([...toggleCells(new Set([1]), [1, 2])].sort()).toEqual([1, 2]);
    expect([...toggleCells(new Set([1, 2, 3]), [1, 2])]).toEqual([3]);
  });
});

describe("paintedCells", () => {
  const surfaceOf = surfaceCells(meta);
  it("lights the cover of a hidden muscle in the normal view only", () => {
    expect([...paintedCells(new Set([10]), "normal", surfaceOf)]).toEqual([10, 11]);
    expect([...paintedCells(new Set([10]), "xray", surfaceOf)]).toEqual([10]);
  });
});

describe("sections", () => {
  it("puts muscle groups under their region, other layers in their own section, and skips empty ones", () => {
    const list = sections(meta, views);
    expect(list.map((s) => s.key)).toEqual(["core", "lower_body", "bones"]);
    expect(list[0].groups[0].cells).toEqual([10, 11]);
  });
});

describe("search", () => {
  it("finds every word in any language, ignoring case and accents", () => {
    expect(search(meta, views, "gesass").structures.map((s) => s.id)).toEqual(["gluteus_r"]);
    expect(search(meta, views, "FEMUR").structures.map((s) => s.id)).toEqual(["femur_r"]);
    expect(search(meta, views, "rucken").groups.map((v) => v.group.id)).toEqual(["back"]);
    expect(search(meta, views, "  ").structures).toEqual([]);
    expect(fold("Hüfte")).toBe("hufte");
  });
});

describe("searchResults", () => {
  const st = (id: string, cell: number, en: string, de?: string): Structure =>
    ({ id, cell, layer: "muscles", side: "midline", names: { en, de } }) as Structure;
  const arm = {
    structures: [
      st("biceps_brachii", 1, "Biceps brachii", "Zweiköpfiger Armmuskel"),
      st("brachialis", 2, "Brachialis"),
      st("biceps_femoris", 3, "Biceps femoris"),
      st("hamstring", 4, "Semitendinosus"),
      st("serratus_anterior", 5, "Serratus anterior"),
    ],
    groups: [
      { id: "biceps", names: { en: "Biceps", de: "Armbeuger" }, structures: ["biceps_brachii", "brachialis"] },
      { id: "hamstrings", names: { en: "Hamstrings" }, structures: ["biceps_femoris", "hamstring"] },
      { id: "serratus", names: { en: "Serratus" }, structures: ["serratus_anterior"] },
      { id: "flexors", names: { en: "Flexors" }, structures: ["biceps_brachii"] },
    ],
  } as unknown as Meta;
  const armViews = groupViews(arm);
  const ids = (q: string) => searchResults(arm, armViews, q).rows.map((r) => r.key);

  it("lists the groups first and the single structures next to them", () => {
    const found = searchResults(arm, armViews, "biceps");
    expect(found.groups.map((v) => v.group.id)).toEqual(["biceps"]);
    expect(found.rows.map((r) => r.key)).toEqual(["biceps_brachii", "biceps_femoris"]);
  });

  it("leaves out a structure that is all there is to a matching group", () => {
    expect(searchResults(arm, armViews, "serratus").groups.map((v) => v.group.id)).toEqual(["serratus"]);
    expect(ids("serratus")).toEqual([]);
    expect(ids("serratus anterior")).toEqual(["serratus_anterior"]); // only the structure matches
  });

  it("is empty for nothing and for nonsense", () => {
    expect(searchResults(arm, armViews, "")).toEqual({ groups: [], rows: [] });
    expect(searchResults(arm, armViews, "xyzzy")).toEqual({ groups: [], rows: [] });
  });

  it("names the groups of a structure, all of them when it is in several", () => {
    const names = groupNames(armViews, "de");
    expect(names.get("biceps_femoris")).toBe("Hamstrings");
    expect(names.get("biceps_brachii")).toBe("Armbeuger, Flexors");
    expect(groupNames(armViews, "en").get("biceps_brachii")).toBe("Biceps, Flexors");
  });
});

describe("chips", () => {
  it("shows a whole group as one chip and the rest structure by structure", () => {
    const list = chips(meta, views, new Set([10, 11, 12]));
    expect(list.map((c) => (c.kind === "group" ? c.view.group.id : c.structure.id))).toEqual(["back", "gluteus_r"]);
  });
});

describe("structureName", () => {
  it("adds the side for paired structures and falls back to English", () => {
    expect(structureName(meta.structures[0], "de")).toBe("Oberschenkelknochen (rechts)");
    expect(structureName(meta.structures[1], "de")).toBe("Multifidus (rechts)");
    expect(structureName(meta.structures[2], "en")).toBe("Thoracolumbar fascia");
  });
});

describe("pairs", () => {
  const right: Structure = {
    id: "biceps_r",
    cell: 1,
    layer: "muscles",
    side: "right",
    mirror: "biceps_l",
    names: { en: "Biceps", de: "Bizeps" },
  };
  const left: Structure = { ...right, id: "biceps_l", cell: 2, side: "left", mirror: "biceps_r" };
  const sternum: Structure = { id: "sternum", cell: 3, layer: "bones", side: "midline", names: { en: "Sternum" } };
  const paired = {
    layers: [],
    structures: [right, left, sternum],
    groups: [{ id: "front", names: { en: "Front" }, structures: ["biceps_r", "biceps_l", "sternum"], region: "core" }],
  } as unknown as Meta;
  const pairedViews = groupViews(paired);

  it("puts the two sides of a pair on one row", () => {
    const rows = pairRows([right, sternum, left]);
    expect(rows.map((r) => r.key)).toEqual(["biceps_r", "sternum"]);
    expect(rows[0]).toMatchObject({ right, left, cells: [1, 2] });
    expect(rows[1]).toMatchObject({ right: undefined, left: undefined, cells: [3] });
  });

  it("keeps a side whose other side is not in the list", () => {
    expect(pairRows([left])).toMatchObject([{ key: "biceps_l", right: undefined, left, cells: [2] }]);
  });

  it("tells none, some and all of the cells highlighted", () => {
    expect(litState([1, 2], new Set())).toBe("none");
    expect(litState([1, 2], new Set([2, 9]))).toBe("some");
    expect(litState([1, 2], new Set([1, 2]))).toBe("all");
  });

  it("labels a whole group, both sides of a pair, and a single side", () => {
    const labels = (cells: number[]) => chipLabels(paired, pairedViews, new Set(cells), "de").map((c) => c.name);
    expect(labels([1, 2, 3])).toEqual(["Front"]);
    expect(labels([1, 2])).toEqual(["Bizeps"]);
    expect(labels([2, 3])).toEqual(["Bizeps (links)", "Sternum"]);
    expect(chipLabels(paired, pairedViews, new Set([1, 2]), "en")[0].cells).toEqual([1, 2]);
  });
});

describe("what a model shows", () => {
  const st = (id: string, cell: number, variants?: Structure["variants"]): Structure =>
    ({ id, cell, layer: "muscles", side: "midline", names: { en: id }, variants }) as Structure;
  const two = {
    layers: [],
    structures: [
      st("both", 1),
      st("outer", 2, ["full", "lite"]),
      st("deep_in_patch", 3, ["full"]),
      st("deep_on_full_patch", 4, ["full"]),
      st("deep_alone", 5, ["full"]),
      st("hand", 6, ["lite"]),
    ],
    groups: [
      { id: "g1", names: { en: "One" }, structures: ["both", "deep_in_patch", "deep_alone"], region: "core" },
      { id: "g2", names: { en: "Two" }, structures: ["deep_alone", "deep_on_full_patch"], region: "core" },
      { id: "g3", names: { en: "Hands" }, structures: ["hand"], region: "core" },
    ],
    patches: [
      { cell: 20, covering: "outer", deep: ["deep_in_patch"], variants: ["full", "lite"] },
      { cell: 21, covering: "both", deep: ["deep_on_full_patch"], variants: ["full"] },
    ],
  } as unknown as Meta;

  it("lists the structures with surface of their own, and the deep ones that show through a patch there", () => {
    expect([...shownOn(two, "full")].sort()).toEqual(
      ["both", "deep_alone", "deep_in_patch", "deep_on_full_patch", "outer"].sort(),
    );
    expect([...shownOn(two, "lite")].sort()).toEqual(["both", "deep_in_patch", "hand", "outer"].sort());
    // the comparison draws both: what either shows
    expect([...shownOn(two, ["full", "lite"])].sort()).toEqual(
      ["both", "deep_alone", "deep_in_patch", "deep_on_full_patch", "hand", "outer"].sort(),
    );
  });

  it("leaves out of the groups what the model does not show, and the groups that are left empty", () => {
    const lite = groupViews(two, shownOn(two, "lite"));
    expect(lite.map((v) => [v.group.id, v.cells])).toEqual([
      ["g1", [1, 3]],
      ["g3", [6]],
    ]);
    expect(groupViews(two).map((v) => v.group.id)).toEqual(["g1", "g2", "g3"]); // without a filter: all
  });

  it("finds only what the model shows", () => {
    const shown = shownOn(two, "lite");
    const found = (q: string) => searchResults(two, groupViews(two, shown), q, shown).rows.map((r) => r.key);
    expect(found("deep")).toEqual(["deep_in_patch"]);
    expect(found("hand")).toEqual([]); // the group "Hands" has the one structure, so it is the group that matches
    expect(searchResults(two, groupViews(two, shown), "hand", shown).groups.map((v) => v.group.id)).toEqual(["g3"]);
    expect(searchResults(two, groupViews(two), "deep").rows).toHaveLength(3);
  });
});

describe("a click on a patch", () => {
  const patch: Patch = { cell: 20, covering: "outer", deep: ["iliacus", "psoas"], variants: ["full", "lite"] };
  const cellOf = new Map([
    ["outer", 2],
    ["iliacus", 3],
    ["psoas", 4],
  ]);

  it("picks the covering structure, which is what the patch shows", () => {
    expect(patchPick(patch, cellOf, new Set())).toEqual([2]);
    expect(patchPick(patch, cellOf, new Set([9]))).toEqual([2]); // some other structure is highlighted
  });

  it("takes away the highlighted ones of the patch instead, so that a red spot clears", () => {
    expect(patchPick(patch, cellOf, new Set([3]))).toEqual([3]);
    expect(patchPick(patch, cellOf, new Set([2, 4, 9]))).toEqual([2, 4]);
  });
});

it("lists the chips by when they were picked, the last first", () => {
  const chip = (name: string, ...cells: number[]) => ({ key: name, name, cells });
  const [femur, pair] = [chip("Femur", 0), chip("Gluteus", 12, 13)];
  expect(newestFirst([femur, pair], new Set([12, 0, 13]))).toEqual([pair, femur]); // its second side came last
  expect(newestFirst([femur, pair], new Set([12, 13, 0]))).toEqual([femur, pair]);
});
