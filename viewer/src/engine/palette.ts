import * as THREE from "three";
import type { Meta, Palette, Rgb } from "./meta";

/** Highlight colour; the UI accent (--accent in app.css) is the same red. */
export const HIGHLIGHT: Rgb = [214, 48, 38];

const SOFT_LAYERS = ["muscles", "connective", "shell"];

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

// Colour for every palette cell: the default colour of the layer whose range contains it.
function defaultCellColors(meta: Meta) {
  const colors: Rgb[] = new Array(meta.palette.cells).fill([200, 200, 200]);
  const soft = new Set<number>();
  for (const layer of meta.layers) {
    for (let c = layer.cells[0]; c <= layer.cells[1]; c++) {
      colors[c] = layer.defaultColor;
      if (SOFT_LAYERS.includes(layer.id)) soft.add(c);
    }
  }
  return { colors, soft };
}

export interface PaintOptions {
  highlight: ReadonlySet<number>;
  solidOnly?: boolean;
  color?: Rgb;
  /** Cells in colours of their own (engine/roles.ts), shown like highlighted ones; the highlight wins. */
  colored?: ReadonlyMap<number, Rgb>;
}

// Rewrite the whole palette. With `solidOnly` the soft-tissue cells that are neither highlighted nor
// coloured get alpha 0, and the shown ones use a brighter shade ramp: their baked occlusion came from
// neighbours that are hidden or translucent then.
export function paintPalette(
  texture: THREE.DataTexture,
  meta: Meta,
  { highlight, solidOnly = false, color = HIGHLIGHT, colored }: PaintOptions,
) {
  const { cells, cellPixels, rows, width, shadeMin, isolateShadeMin } = meta.palette;
  const { colors, soft } = defaultCellColors(meta);
  const data = texture.image.data as Uint8Array;
  for (let c = 0; c < cells; c++) {
    const own = highlight.has(c) ? color : colored?.get(c);
    const lit = own !== undefined;
    const base = own ?? colors[c];
    const alpha = solidOnly && soft.has(c) && !lit ? 0 : 255;
    for (let r = 0; r < rows; r++) {
      const floor = solidOnly && lit ? isolateShadeMin : shadeMin;
      const factor = floor + (1 - floor) * (r / (rows - 1));
      for (let p = 0; p < cellPixels; p++) {
        const i = (r * width + c * cellPixels + p) * 4;
        data[i] = Math.round(base[0] * factor);
        data[i + 1] = Math.round(base[1] * factor);
        data[i + 2] = Math.round(base[2] * factor);
        data[i + 3] = alpha;
      }
    }
  }
  texture.needsUpdate = true;
}
