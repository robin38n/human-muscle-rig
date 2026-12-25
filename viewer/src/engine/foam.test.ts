import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { beads, grain } from "./foam";
import type { Vec3 } from "./meta";

const SIDE = 256;
const COLOR: Vec3 = [88, 232, 152];
const { color, normal } = beads(COLOR);
const at = (map: Uint8Array, x: number, y: number) => [...map.slice(4 * (y * SIDE + x), 4 * (y * SIDE + x) + 3)];

describe("the grain of foam", () => {
  it("is worked out once, as one of its maps is first read", () => {
    const { map, normalMap } = grain(COLOR);
    const read = () => [map, normalMap].map(({ image }) => (image as { data: Uint8Array }).data);
    const first = read();
    expect(first).toEqual([color, normal]);
    expect(read().map((data, k) => data === first[k])).toEqual([true, true]); // not made again
  });

  it("is the same every time, and at the pixels the guide gives as it says", () => {
    expect(beads(COLOR)).toEqual({ color, normal });
    const guide = readFileSync(new URL("../../../docs/integration/prop-looks.md", import.meta.url), "utf8");
    const said = guide.split("To check a port, the colour")[1].split("\n")[0];
    const pixels = [...said.matchAll(/\((\d+), (\d+)\)[^;]*? (\d+, \d+, \d+) and (\d+, \d+, \d+)/g)];
    expect(pixels.length).toBe(4);
    for (const [, x, y, shade, relief] of pixels) {
      expect(at(color, +x, +y).join(", "), `${x}, ${y}`).toBe(shade);
      expect(at(normal, +x, +y).join(", "), `${x}, ${y}`).toBe(relief);
    }
  });

  it("repeats without a seam", () => {
    // from one column or row to the next the colours change across the tile's border as between other rows of beads
    const step = (one: [number, number][], next: [number, number][]) =>
      one.reduce((sum, p, k) => sum + Math.abs(at(color, ...p)[1] - at(color, ...next[k])[1]), 0) / one.length;
    const line = (k: number, along: boolean) =>
      Array.from({ length: SIDE }, (_, i) => (along ? [i, k] : [k, i]) as [number, number]);
    for (const along of [true, false]) {
      const within = [63, 127, 191].map((k) => step(line(k, along), line(k + 1, along)));
      expect(step(line(SIDE - 1, along), line(0, along))).toBeLessThan(1.5 * Math.max(...within));
    }
  });

  it("is lit from every side: its normals point out of the foam", () => {
    let least = 255;
    for (let k = 2; k < normal.length; k += 4) least = Math.min(least, normal[k]);
    expect(least).toBeGreaterThan(127.5 + 127.5 * Math.cos((60 * Math.PI) / 180));
  });
});
