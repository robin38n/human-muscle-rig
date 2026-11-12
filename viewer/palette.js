import * as THREE from "three";

// Highlight colour used by the UI.
export const HIGHLIGHT = [214, 48, 38];

const SOFT_LAYERS = ["muscles", "connective", "shell"];

export function createPaletteTexture(palette) {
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
function defaultCellColors(meta) {
  const colors = new Array(meta.palette.cells).fill([200, 200, 200]);
  const soft = new Set();
  for (const layer of meta.layers) {
    for (let c = layer.cells[0]; c <= layer.cells[1]; c++) {
      colors[c] = layer.defaultColor;
      if (SOFT_LAYERS.includes(layer.id)) soft.add(c);
    }
  }
  return { colors, soft };
}

// Rewrite the whole palette. With `solidOnly` the soft-tissue cells that are not highlighted get alpha 0,
// and the highlighted ones use a brighter shade ramp: their baked occlusion came from neighbours that
// are hidden or translucent then.
export function paintPalette(texture, meta, { highlight, solidOnly = false, color = HIGHLIGHT }) {
  const { cells, cellPixels, rows, width, shadeMin, isolateShadeMin } = meta.palette;
  const { colors, soft } = defaultCellColors(meta);
  const data = texture.image.data;
  for (let c = 0; c < cells; c++) {
    const lit = highlight.has(c);
    const base = lit ? color : colors[c];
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
