import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { Meta } from "./meta";
import type { Model } from "./model";
import { createPicker } from "./pick";

const meta = { palette: { width: 8, height: 2, cells: 4, cellPixels: 2 } } as Meta;

describe("the picker", () => {
  it("finds the cell drawn at a pixel, and none in the background or where the equipment shines", async () => {
    let drawn = [0, 0, 0, 0];
    const renderer = {
      getClearAlpha: () => 1,
      readRenderTargetPixels: (...read: unknown[]) => (read[5] as Uint8Array).set(drawn),
      readRenderTargetPixelsAsync: async (...read: unknown[]) => (read[5] as Uint8Array).set(drawn),
      ...Object.fromEntries(
        ["getClearColor", "setRenderTarget", "setClearColor", "clear", "render"].map((k) => [k, vi.fn()]),
      ),
    } as unknown as THREE.WebGLRenderer;
    const picker = createPicker(renderer, new THREE.Scene(), { layers: {} } as Model, meta);
    const found = (...pixel: number[]) => {
      drawn = pixel;
      return picker.cell(new THREE.PerspectiveCamera(), 0, 0, 10, 10);
    };
    expect(found(3, 0, 255, 255)).toBe(3);
    expect(found(0, 0, 0, 0)).toBeNull();
    expect(found(120, 122, 126, 255)).toBeNull(); // steel in the shade
    expect(found(255, 255, 255, 255)).toBeNull(); // its highlight, as bright as a cell's mark
    expect(found(250, 253, 255, 255)).toBeNull();
    drawn = [2, 0, 255, 255];
    expect(await picker.cellSoon(new THREE.PerspectiveCamera(), 0, 0, 10, 10)).toBe(2);
  });
});
