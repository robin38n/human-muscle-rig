import { describe, expect, it } from "vitest";
import type { Meta } from "./engine/meta";
import {
  chips,
  fold,
  groupViews,
  paintedCells,
  search,
  sections,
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
