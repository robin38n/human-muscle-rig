import { describe, expect, it } from "vitest";
import type { Meta } from "./meta";
import { HIGHLIGHT, createPaletteTexture, paintPalette } from "./palette";
import { ROLE_COLORS, roleColor, roleColors } from "./roles";

const meta = {
  palette: { cells: 4, cellPixels: 2, rows: 3, width: 8, height: 3, shadeMin: 0.5, isolateShadeMin: 0.75 },
  layers: [
    { id: "bones", index: 1, cells: [0, 1], defaultColor: [200, 100, 0] },
    { id: "muscles", index: 0, cells: [2, 3], defaultColor: [100, 100, 100] },
  ],
  structures: [],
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

  it("paints cells in colours of their own like highlighted ones, under the highlight", () => {
    const texture = createPaletteTexture(meta.palette);
    const colored = new Map<number, [number, number, number]>([
      [2, [0, 100, 200]],
      [3, [0, 100, 200]],
    ]);
    paintPalette(texture, meta, { highlight: new Set([3]), colored, solidOnly: true });
    const data = texture.image.data as Uint8Array;
    expect(pixel(data, 2, 2)).toEqual([0, 100, 200, 255]); // shown, in its colour
    expect(pixel(data, 2, 0)).toEqual([0, 75, 150, 255]); // on the brighter ramp
    expect(pixel(data, 3, 2)).toEqual([...HIGHLIGHT, 255]);
  });

  it("gives every range of a layer its colour, and a structure its own", () => {
    const [bones, muscles] = meta.layers;
    const split = {
      ...meta,
      layers: [
        { ...bones, cells: [1, 1] },
        { ...muscles, cells: [0, 0], moreCells: [[2, 3]] },
      ],
      structures: [{ id: "iris", cell: 3, defaultColor: [10, 20, 30] }],
    } as unknown as Meta;
    const texture = createPaletteTexture(meta.palette);
    paintPalette(texture, split, { highlight: new Set() });
    const data = texture.image.data as Uint8Array;
    expect([0, 1, 2, 3].map((c) => pixel(data, c, 2).slice(0, 3))).toEqual([
      [100, 100, 100],
      [200, 100, 0],
      [100, 100, 100],
      [10, 20, 30],
    ]);
    paintPalette(texture, split, { highlight: new Set(), solidOnly: true });
    expect([0, 1, 2, 3].map((c) => pixel(data, c, 2)[3])).toEqual([0, 255, 0, 0]); // soft tissue in every range
  });

  it("shades what others were taken away from more brightly", () => {
    const texture = createPaletteTexture(meta.palette);
    paintPalette(texture, meta, { highlight: new Set(), bared: new Set([2]) });
    const data = texture.image.data as Uint8Array;
    expect(pixel(data, 2, 0)).toEqual([75, 75, 75, 255]);
    expect(pixel(data, 3, 0)).toEqual([50, 50, 50, 255]);
  });

  it("darkens a structure by channel and passes its upper shades into another one's colour, as long as it is not lit", () => {
    const [bones, muscles] = meta.layers;
    const faded = {
      ...meta,
      layers: [bones, muscles],
      structures: [
        { id: "skin", cell: 2, defaultColor: [200, 100, 80], shadeMin: [0.8, 0.4, 0.3] },
        { id: "lips", cell: 3, defaultColor: [180, 60, 60], fades: { into: "skin", from: 0.5 } },
      ],
    } as unknown as Meta;
    const texture = createPaletteTexture(meta.palette);
    paintPalette(texture, faded, { highlight: new Set() });
    const data = texture.image.data as Uint8Array;
    const ramp = (c: number) => [0, 1, 2].map((r) => pixel(data, c, r).slice(0, 3));
    expect(ramp(2)).toEqual([
      [160, 40, 24],
      [180, 70, 52],
      [200, 100, 80],
    ]);
    expect(ramp(3)).toEqual([
      [90, 30, 30],
      [180, 60, 60], // its own colour at `from`
      [200, 100, 80], // the skin's at the top
    ]);
    paintPalette(texture, faded, { highlight: new Set([3]) });
    expect(ramp(3)).toEqual([0.5, 0.75, 1].map((k) => HIGHLIGHT.map((v) => Math.round(v * k))));
  });

  it("leaves out the cells a shown cover hides, highlighted or not", () => {
    const texture = createPaletteTexture(meta.palette);
    paintPalette(texture, meta, { highlight: new Set([3]), hidden: new Set([2, 3]) });
    const data = texture.image.data as Uint8Array;
    expect(pixel(data, 2, 2)[3]).toBe(0);
    expect(pixel(data, 3, 2)[3]).toBe(0);
    expect(pixel(data, 0, 2)).toEqual([200, 100, 0, 255]); // the bone, not hidden, as it was
  });
});

// A covering muscle (cell 2) with a patch (cell 6) over two deep ones (3, 4); 5 is another muscle, 7 a spare cell.
const patched = {
  palette: { cells: 8, cellPixels: 2, rows: 3, width: 16, height: 3, shadeMin: 0.5, isolateShadeMin: 0.75 },
  layers: [
    { id: "bones", index: 1, cells: [0, 1], defaultColor: [200, 100, 0] },
    { id: "muscles", index: 0, cells: [2, 7], defaultColor: [100, 100, 100] },
  ],
  structures: [
    { id: "cover", cell: 2 },
    { id: "deep", cell: 3 },
    { id: "deeper", cell: 4 },
    { id: "other", cell: 5 },
  ],
  patches: [
    { cell: 6, covering: "cover", deep: ["deep", "deeper"], variants: ["full", "lite"] },
    { cell: 7, covering: "nowhere", deep: ["deep"], variants: ["full"] },
  ],
} as unknown as Meta;

const COVER = 2;
const PATCH = 6;
const MUSCLE = [100, 100, 100];
type Options = Parameters<typeof paintPalette>[2];

// RGBA of cell `c` at shade row `r` (the brightest by default).
function painted(options: Options) {
  const texture = createPaletteTexture(patched.palette);
  paintPalette(texture, patched, options);
  const data = texture.image.data as Uint8Array;
  return (c: number, r = 2) => {
    const i = (r * patched.palette.width + c * patched.palette.cellPixels) * 4;
    return [...data.slice(i, i + 4)];
  };
}

const roles = (given: Parameters<typeof roleColors>[0]) => ({
  highlight: new Set<number>(),
  roles: given,
  colored: roleColors(given),
});

describe("patches in the normal view", () => {
  it("show the covering structure's own paint when nothing is chosen", () => {
    const cell = painted({ highlight: new Set() });
    expect(cell(PATCH)).toEqual([...MUSCLE, 255]);
    expect(cell(PATCH)).toEqual(cell(COVER));
  });

  it("take the highlight of the covering or of any deep structure", () => {
    for (const chosen of [2, 3, 4]) {
      const cell = painted({ highlight: new Set([chosen]) });
      expect(cell(PATCH), `cell ${chosen}`).toEqual([...HIGHLIGHT, 255]);
    }
    expect(painted({ highlight: new Set([5]) })(PATCH)).toEqual([...MUSCLE, 255]); // not a structure of the patch
  });

  it("take the strongest role among their structures, in the order of ROLES", () => {
    const stretched = painted(roles({ stretched: [COVER], holds: [3] }));
    expect(stretched(PATCH)).toEqual([...ROLE_COLORS.holds, 255]);
    const drives = painted(roles({ holds: [COVER], assists: [3], drives: [4] }));
    expect(drives(PATCH)).toEqual([...ROLE_COLORS.drives, 255]);
    expect(drives(COVER)).toEqual([...ROLE_COLORS.holds, 255]); // the covering cell keeps its own
    expect(painted(roles({ stretched: [5] }))(PATCH)).toEqual([...MUSCLE, 255]);
  });

  it("take the role before the intensity, and of that role the highest intensity among them", () => {
    const given = {
      drives: new Map([[3, 0.2]]),
      assists: new Map([
        [COVER, 1],
        [4, 0.9],
      ]),
    };
    expect(painted(roles(given))(PATCH)).toEqual([...roleColor("drives", 0.2), 255]);
    const assists = {
      assists: new Map([
        [COVER, 0.3],
        [4, 0.9],
      ]),
    };
    expect(painted(roles(assists))(PATCH)).toEqual([...roleColor("assists", 0.9), 255]);
    expect(painted(roles(assists))(COVER)).toEqual([...roleColor("assists", 0.3), 255]);
  });

  it("show the covering structure's role when only it has one, and the colour the app chose", () => {
    expect(painted(roles({ assists: [COVER] }))(PATCH)).toEqual([...ROLE_COLORS.assists, 255]);
    const own = new Map<number, [number, number, number]>([[3, [0, 100, 200]]]);
    expect(painted({ highlight: new Set(), roles: { drives: [3] }, colored: own })(PATCH)).toEqual([0, 100, 200, 255]);
  });

  it("put the highlight before every role", () => {
    const cell = painted({ ...roles({ drives: [COVER, 3] }), highlight: new Set([4]) });
    expect(cell(PATCH)).toEqual([...HIGHLIGHT, 255]);
  });

  it("copy the covering paint when the roles are not given", () => {
    const colored = new Map<number, [number, number, number]>([[COVER, [0, 100, 200]]]);
    expect(painted({ highlight: new Set(), colored })(PATCH)).toEqual([0, 100, 200, 255]);
    expect(painted({ highlight: new Set(), colored: new Map([[3, [0, 100, 200]]]) })(PATCH)).toEqual([...MUSCLE, 255]);
  });

  it("shade like any cell, from shadeMin to full colour", () => {
    const cell = painted({ highlight: new Set([3]) });
    expect(cell(PATCH, 0)).toEqual([...HIGHLIGHT.map((v) => Math.round(v * 0.5)), 255]);
    expect(cell(PATCH, 2)).toEqual([...HIGHLIGHT, 255]);
  });
});

describe("patches in isolate and x-ray", () => {
  it("copy the covering cell, so that a chosen deep structure shows itself", () => {
    const cell = painted({ highlight: new Set([3]), solidOnly: true });
    expect(cell(PATCH)).toEqual([...MUSCLE, 0]); // cut away like the covering structure
    expect(cell(PATCH)).toEqual(cell(COVER));
    expect(cell(3)[3]).toBe(255);
  });

  it("show a chosen covering structure's patch in its colour, on the brighter ramp like the structure", () => {
    const cell = painted({ highlight: new Set([COVER]), solidOnly: true });
    expect(cell(PATCH, 0)).toEqual([...HIGHLIGHT.map((v) => Math.round(v * 0.75)), 255]);
    for (const row of [0, 1, 2]) expect(cell(PATCH, row)).toEqual(cell(COVER, row));
  });

  it("ignore roles of the deep structures", () => {
    const cell = painted({ ...roles({ drives: [3] }), solidOnly: true });
    expect(cell(PATCH)).toEqual([...MUSCLE, 0]);
  });

  it("copy on the veil too, painted without solidOnly", () => {
    const veil = painted({ highlight: new Set([3]), copyPatches: true });
    expect(veil(PATCH)).toEqual([...MUSCLE, 255]);
    expect(painted({ highlight: new Set([3]) })(PATCH)).toEqual([...HIGHLIGHT, 255]);
  });
});
