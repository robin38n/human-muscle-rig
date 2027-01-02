import * as THREE from "three";
import { type Meta, type Palette, type Rgb, layersOf } from "./meta";

export const HIGHLIGHT: Rgb = [214, 48, 38];

export const SOFT_LAYERS: ReadonlySet<string> = new Set(["muscles", "connective", "shell"]);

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

const plain = new WeakMap<Meta, ReturnType<typeof defaultCellColors>>();

function plainColors(meta: Meta) {
  const known = plain.get(meta) ?? defaultCellColors(meta);
  plain.set(meta, known);
  return known;
}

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
  return { colors, soft };
}

export interface PaintOptions {
  highlight: ReadonlySet<number>;
  solidOnly?: boolean;
  colored?: ReadonlyMap<number, Rgb>;
  copyPatches?: boolean;
  bared?: ReadonlySet<number>;
  glass?: ReadonlySet<number>;
  veil?: boolean;
}

interface Paint {
  base: Rgb;
  alpha: number;
  floor: number;
}

function paintPatches(paints: Paint[], meta: Meta, options: PaintOptions) {
  if (!meta.patches?.length) return;
  const { highlight, solidOnly, copyPatches = solidOnly, glass } = options;
  const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
  for (const patch of meta.patches) {
    const cover = cellOf.get(patch.covering);
    if (cover === undefined) continue;
    const lit = !copyPatches && !glass?.has(cover) && patch.deep.some((id) => highlight.has(cellOf.get(id) ?? -1));
    paints[patch.cell] = lit ? { base: HIGHLIGHT, alpha: 255, floor: meta.palette.shadeMin } : paints[cover];
  }
}

export function paintPalette(texture: THREE.DataTexture, meta: Meta, options: PaintOptions) {
  const { highlight, solidOnly = false, colored, glass, veil = false } = options;
  const { cells, cellPixels, rows, width, shadeMin, isolateShadeMin } = meta.palette;
  const { colors, soft } = plainColors(meta);
  const data = texture.image.data as Uint8Array;
  const paints: Paint[] = [];
  for (let c = 0; c < cells; c++) {
    const own = highlight.has(c) ? HIGHLIGHT : colored?.get(c);
    const lit = own !== undefined;
    paints.push({
      base: own ?? colors[c],
      alpha: (solidOnly && soft.has(c) && !lit) || (glass && glass.has(c) !== veil) ? 0 : 255,
      floor: (solidOnly && lit) || options.bared?.has(c) ? isolateShadeMin : shadeMin,
    });
  }
  paintPatches(paints, meta, options);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cells; c++) {
      const { base, alpha, floor } = paints[c];
      const shade = floor + (1 - floor) * (r / (rows - 1));
      const [red, green, blue] = base.map((v) => Math.round(v * shade));
      const end = (r * width + (c + 1) * cellPixels) * 4;
      for (let at = end - 4 * cellPixels; at < end; at += 4) {
        data[at] = red;
        data[at + 1] = green;
        data[at + 2] = blue;
        data[at + 3] = alpha;
      }
    }
  }
  texture.needsUpdate = true;
}
