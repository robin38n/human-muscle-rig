import * as THREE from "three";
import type { Vec3 } from "./meta";

export const TILE = 0.128;
const PIXELS = 256;
const BEADS = 24;
const JITTER = 0.35;
const TONE = 0.16;
const FLECK = { share: 0.15, tone: 0.12 };
const GROOVE = 0.0013;
const DEPTH = 0.0006;
const SHADE = 0.55;

export function beads(foam: Vec3): { color: Uint8Array; normal: Uint8Array } {
  let state = 7;
  const next = () => (state = (Math.imul(state, 1103515245) + 12345) & 0x7fffffff) / 2 ** 31;
  const middles = Array.from({ length: BEADS * BEADS }, (_, k) => {
    const [i, j] = [k % BEADS, Math.floor(k / BEADS)];
    const x = i + 0.5 + (j % 2) / 2 + JITTER * (2 * next() - 1);
    const y = j + 0.5 + JITTER * (2 * next() - 1);
    const tone = 1 + TONE * (2 * next() - 1);
    return { x, y, tone: next() < FLECK.share ? FLECK.tone * tone : tone };
  });
  const height = new Float64Array(PIXELS * PIXELS);
  const tone = new Float64Array(PIXELS * PIXELS);
  for (let p = 0; p < height.length; p++) {
    const [x, y] = [p % PIXELS, Math.floor(p / PIXELS)].map((k) => ((k + 0.5) * BEADS) / PIXELS);
    let [nearest, second] = [Infinity, Infinity];
    for (let dj = -2; dj <= 2; dj++)
      for (let di = -2; di <= 2; di++) {
        const [i, j] = [Math.floor(x) + di, Math.floor(y) + dj];
        const bead = middles[wrap(j, BEADS) * BEADS + wrap(i, BEADS)];
        const far = Math.hypot(bead.x + i - wrap(i, BEADS) - x, bead.y + j - wrap(j, BEADS) - y);
        if (far < nearest) [nearest, second, tone[p]] = [far, nearest, bead.tone];
        else if (far < second) second = far;
      }
    const up = Math.min(1, ((second - nearest) * TILE) / BEADS / GROOVE);
    height[p] = up * up * (3 - 2 * up);
  }
  const base = new THREE.Color().setRGB(foam[0] / 255, foam[1] / 255, foam[2] / 255, THREE.SRGBColorSpace);
  const color = new Uint8Array(4 * height.length);
  const normal = new Uint8Array(4 * height.length);
  const steep = (DEPTH * PIXELS) / TILE / 2;
  for (let p = 0; p < height.length; p++) {
    const [x, y] = [p % PIXELS, Math.floor(p / PIXELS)];
    const at = (x: number, y: number) => height[wrap(y, PIXELS) * PIXELS + wrap(x, PIXELS)];
    const light = base.clone().multiplyScalar(tone[p] * (SHADE + (1 - SHADE) * height[p]));
    const { r, g, b } = light.convertLinearToSRGB();
    color.set([...[r, g, b].map((c) => Math.min(255, Math.round(255 * c))), 255], 4 * p);
    const slope = [steep * (at(x - 1, y) - at(x + 1, y)), steep * (at(x, y - 1) - at(x, y + 1)), 1];
    const length = Math.hypot(...slope);
    normal.set([...slope.map((s) => Math.round(127.5 + (127.5 * s) / length)), 255], 4 * p);
  }
  return { color, normal };
}

const wrap = (k: number, n: number) => ((k % n) + n) % n;

export function grain(foam: Vec3): { map: THREE.Texture; normalMap: THREE.Texture } {
  let both: ReturnType<typeof beads> | undefined;
  const texture = (of: "color" | "normal", space: THREE.ColorSpace) => {
    const made = new THREE.DataTexture(null, PIXELS, PIXELS);
    Object.defineProperty(made.image, "data", { get: () => (both ??= beads(foam))[of] });
    made.wrapS = made.wrapT = THREE.RepeatWrapping;
    made.magFilter = THREE.LinearFilter;
    made.minFilter = THREE.LinearMipmapLinearFilter;
    made.generateMipmaps = true;
    made.anisotropy = 4;
    made.colorSpace = space;
    made.needsUpdate = true;
    return made;
  };
  return { map: texture("color", THREE.SRGBColorSpace), normalMap: texture("normal", THREE.NoColorSpace) };
}
