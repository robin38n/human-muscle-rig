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

  it("counts how much is seen of some cells through each camera", () => {
    const cameras = [1, 2, 3].map(() => new THREE.PerspectiveCamera());
    const seen: THREE.Camera[] = [];
    const renderer = {
      getClearAlpha: () => 1,
      // of cell 1 two pixels in the first picture and one in the last, one of cell 3 there too, and steel in the second
      readRenderTargetPixels: (
        ...[, , , width, height, into]: [unknown, unknown, unknown, number, number, Uint8Array]
      ) => {
        const picture = (4 * width * height) / cameras.length;
        for (const at of [0, 40, 2 * picture]) into.set([1, 0, 255, 255], at);
        into.set([3, 0, 255, 255], 2 * picture + 4);
        into.set([1, 0, 126, 255], picture + 8);
      },
      render: (_: THREE.Scene, camera: THREE.Camera) => seen.push(camera),
      ...Object.fromEntries(["getClearColor", "setRenderTarget", "setClearColor", "clear"].map((k) => [k, vi.fn()])),
    } as unknown as THREE.WebGLRenderer;
    const picker = createPicker(renderer, new THREE.Scene(), { layers: {} } as Model, meta);
    expect(picker.count(new Set([1]), cameras)).toEqual([2, 0, 1]);
    expect(picker.count(new Set([1, 3]), cameras)).toEqual([2, 0, 2]);
    expect(seen).toEqual([...cameras, ...cameras]);
  });
});
