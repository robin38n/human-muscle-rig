import { describe, expect, it } from "vitest";
import type { Meta } from "./engine/meta";
import { groupsByLayer, label, paintedCells, structureName, surfaceCells, toggleCells } from "./selection";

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
  ],
  groups: [
    { id: "back", names: { en: "Back", de: "Rücken" }, structures: ["multifidus_r", "tlf", "missing"] },
    { id: "legs", names: { en: "Leg bones" }, structures: ["femur_r"] },
  ],
} as unknown as Meta;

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

describe("groupsByLayer", () => {
  it("files groups under the layer of their first structure and skips empty layers and unknown ids", () => {
    const sections = groupsByLayer(meta);
    expect(sections.map((s) => s.layer.id)).toEqual(["muscles", "bones"]);
    expect(sections[0].groups[0].cells).toEqual([10, 11]);
  });
});

describe("labels", () => {
  it("adds the side for paired structures and falls back to English", () => {
    expect(structureName(meta.structures[0], "de")).toBe("Oberschenkelknochen (rechts)");
    expect(structureName(meta.structures[1], "de")).toBe("Multifidus (rechts)");
    expect(structureName(meta.structures[2], "en")).toBe("Thoracolumbar fascia");
    expect(label("side_bend_left")).toBe("side bend left");
  });
});
