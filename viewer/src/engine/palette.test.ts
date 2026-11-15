import { describe, expect, it } from "vitest";
import type { Meta } from "./meta";
import { HIGHLIGHT, createPaletteTexture, paintPalette } from "./palette";

const meta = {
  palette: { cells: 4, cellPixels: 2, rows: 3, width: 8, height: 3, shadeMin: 0.5, isolateShadeMin: 0.75 },
  layers: [
    { id: "bones", index: 1, cells: [0, 1], defaultColor: [200, 100, 0] },
    { id: "muscles", index: 0, cells: [2, 3], defaultColor: [100, 100, 100] },
  ],
} as unknown as Meta;

// RGBA of cell `c`, shade row `r`, first pixel.
function pixel(data: Uint8Array, c: number, r: number) {
  const i = (r * meta.palette.width + c * meta.palette.cellPixels) * 4;
  return [...data.slice(i, i + 4)];
}

describe("paintPalette", () => {
  it("shades each cell from shadeMin to full colour and paints the highlight red", () => {
    const texture = createPaletteTexture(meta.palette);
    paintPalette(texture, meta, { highlight: new Set([3]) });
    const data = texture.image.data as Uint8Array;
    expect(pixel(data, 0, 0)).toEqual([100, 50, 0, 255]);
    expect(pixel(data, 0, 2)).toEqual([200, 100, 0, 255]);
    expect(pixel(data, 3, 2)).toEqual([...HIGHLIGHT, 255]);
  });

  it("cuts out soft tissue that is not highlighted when only solid cells are drawn", () => {
    const texture = createPaletteTexture(meta.palette);
    paintPalette(texture, meta, { highlight: new Set([3]), solidOnly: true });
    const data = texture.image.data as Uint8Array;
    expect(pixel(data, 0, 0)[3]).toBe(255); // bone stays
    expect(pixel(data, 2, 0)[3]).toBe(0); // muscle not highlighted
    expect(pixel(data, 3, 0)).toEqual([...HIGHLIGHT.map((v) => Math.round(v * 0.75)), 255]);
  });
});
