import * as THREE from "three";
import { type Meta, type Palette, type Rgb, layersOf } from "./meta";
import { ROLES, type Roles, intensities, roleColor } from "./roles";

/** Highlight colour; the UI accent (--accent in app.css) is the same red. */
export const HIGHLIGHT: Rgb = [214, 48, 38];

/** The layers that x-ray veils and isolate cuts out: all of the full model and what lies beside it but the bones. */
export const SOFT_LAYERS: ReadonlySet<string> = new Set([
  "muscles",
  "connective",
  "shell",
  "fat",
  "skin",
  "hair",
  "head",
  "head_skin",
]);

export function createPaletteTexture(palette: Palette): THREE.DataTexture {
  const data = new Uint8Array(palette.width * palette.height * 4);
  const texture = new THREE.DataTexture(data, palette.width, palette.height, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.flipY = false;
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  texture.wrapS = texture.wrapT = THREE.ClampToEdgeWrapping;
  return texture;
}

/** How a cell darkens where it does not as the rest: `Structure.shadeMin` and `Structure.fades`. */
interface Shades {
  floor?: Rgb;
  into?: Rgb;
  from: number;
}

// Colour for every palette cell: that of the structure it belongs to where it has one of its own, else the default
// colour of the layer whose ranges contain it; and the shades of those that have their own.
function defaultCellColors(meta: Meta) {
  const colors: Rgb[] = new Array(meta.palette.cells).fill([200, 200, 200]);
  const soft = new Set<number>();
  for (const layer of layersOf(meta)) {
    for (const [first, last] of [layer.cells, ...(layer.moreCells ?? [])]) {
      for (let c = first; c <= last; c++) {
        colors[c] = layer.defaultColor;
        if (SOFT_LAYERS.has(layer.id)) soft.add(c);
      }
    }
  }
  for (const s of meta.structures) if (s.defaultColor) colors[s.cell] = s.defaultColor;
  const shades = new Map<number, Shades>();
  for (const { cell, shadeMin, fades } of meta.structures) {
    if (!shadeMin && !fades) continue;
    const into = fades && colors[meta.structures.find((s) => s.id === fades.into)!.cell];
    shades.set(cell, { floor: shadeMin, into, from: fades?.from ?? 1 });
  }
  return { colors, soft, shades };
}

export interface PaintOptions {
  highlight: ReadonlySet<number>;
  solidOnly?: boolean;
  color?: Rgb;
  /** Cells in colours of their own (engine/roles.ts), shown like highlighted ones; the highlight wins. */
  colored?: ReadonlyMap<number, Rgb>;
  /** The cells behind `colored`, by role: a patch takes the strongest role among its structures, then intensity. */
  roles?: Roles;
  /** Their colours are those of the work at one moment (engine/roles.ts). */
  atWork?: boolean;
  /** Patch cells copy their covering cell: isolate and x-ray, the veil of x-ray too. Default: with `solidOnly`. */
  copyPatches?: boolean;
  /** Cells left out whatever else applies: what a shown cover hides (state.svelte.ts). */
  hidden?: ReadonlySet<number>;
  /** Cells on the brighter shade ramp in any mode: deep structures that what was taken away may bare. */
  bared?: ReadonlySet<number>;
}

interface Paint {
  base: Rgb;
  alpha: number;
  floor: number;
  /** Shades of its own, where it shows its own colour. */
  own?: Shades;
}

// The paint of every patch cell (meta.patches, docs/INTEGRATION.md "Patches"). In the normal view the first that
// applies: the highlight of the covering or of a deep structure, the strongest role among them, the covering's own
// paint. Isolate and x-ray copy the covering cell, so that the deep structure shows itself there.
function paintPatches(paints: Paint[], meta: Meta, options: PaintOptions) {
  if (!meta.patches?.length) return;
  const { highlight, color = HIGHLIGHT, colored, roles, atWork, solidOnly, copyPatches = solidOnly } = options;
  const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
  const byRole = ROLES.map((role) => intensities(roles?.[role]));
  const shown = { alpha: 255, floor: meta.palette.shadeMin };
  for (const patch of meta.patches) {
    const cover = cellOf.get(patch.covering);
    if (cover === undefined) continue;
    paints[patch.cell] = paints[cover];
    if (copyPatches) continue;
    const cells = [cover, ...patch.deep.map((id) => cellOf.get(id)).filter((c): c is number => c !== undefined)];
    if (cells.some((c) => highlight.has(c))) {
      paints[patch.cell] = { ...shown, base: color };
      continue;
    }
    for (const [i, role] of ROLES.entries()) {
      // the strongest role among them, at its highest intensity there
      const found = cells.filter((c) => byRole[i].has(c));
      if (!found.length) continue;
      const cell = found.reduce((a, b) => (byRole[i].get(b)! > byRole[i].get(a)! ? b : a));
      paints[patch.cell] = { ...shown, base: colored?.get(cell) ?? roleColor(role, byRole[i].get(cell), atWork) };
      break;
    }
  }
}

// Rewrite the whole palette. With `solidOnly` the soft-tissue cells that are neither highlighted nor
// coloured get alpha 0, and the shown ones use a brighter shade ramp: their baked occlusion came from
// neighbours that are hidden or translucent then. So do the `bared` ones, whose neighbours were taken away.
export function paintPalette(texture: THREE.DataTexture, meta: Meta, options: PaintOptions) {
  const { highlight, solidOnly = false, color = HIGHLIGHT, colored } = options;
  const { cells, cellPixels, rows, width, shadeMin, isolateShadeMin } = meta.palette;
  const { colors, soft, shades } = defaultCellColors(meta);
  const data = texture.image.data as Uint8Array;
  const paints: Paint[] = [];
  for (let c = 0; c < cells; c++) {
    const own = highlight.has(c) ? color : colored?.get(c);
    const lit = own !== undefined;
    paints.push({
      base: own ?? colors[c],
      alpha: solidOnly && soft.has(c) && !lit ? 0 : 255,
      floor: (solidOnly && lit) || options.bared?.has(c) ? isolateShadeMin : shadeMin,
      own: lit || options.bared?.has(c) ? undefined : shades.get(c),
    });
  }
  paintPatches(paints, meta, options);
  for (const c of options.hidden ?? []) paints[c] = { ...paints[c], alpha: 0 };
  for (let c = 0; c < cells; c++) {
    const { base, alpha, floor, own } = paints[c];
    const { into, from } = own ?? { from: 1 };
    for (let r = 0; r < rows; r++) {
      const shade = r / (rows - 1);
      const color = base.map((v, k) => {
        const least = own?.floor?.[k] ?? floor;
        const dark = v * (least + (1 - least) * Math.min(shade / from, 1));
        return Math.round(into ? dark + ((into[k] - dark) * Math.max(shade - from, 0)) / (1 - from) : dark);
      });
      for (let p = 0; p < cellPixels; p++) data.set([...color, alpha], (r * width + c * cellPixels + p) * 4);
    }
  }
  texture.needsUpdate = true;
}
