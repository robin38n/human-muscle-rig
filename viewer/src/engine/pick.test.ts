import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Meta } from "./meta";
import type { Model } from "./model";
import { createPicker } from "./pick";

afterEach(() => vi.restoreAllMocks());

const meta = { palette: { width: 8, height: 2, cells: 4, cellPixels: 2 } } as Meta;

// The picker holds its GPU resources once it has drawn; here it only exists, which is all that dispose needs.
describe("the picker", () => {
  it("lets go of its render target, its id texture and its two materials when asked, not before", () => {
    const gone = [
      vi.spyOn(THREE.RenderTarget.prototype, "dispose"),
      vi.spyOn(THREE.Texture.prototype, "dispose"),
      vi.spyOn(THREE.Material.prototype, "dispose"),
    ];
    const picker = createPicker({} as THREE.WebGLRenderer, new THREE.Scene(), { layers: {} } as Model, meta);
    expect(gone.map((spy) => spy.mock.calls.length)).toEqual([0, 0, 0]);
    picker.dispose();
    expect(gone.map((spy) => spy.mock.calls.length)).toEqual([1, 1, 2]);
  });

  it("finds the cell drawn at a pixel, and none in the background or where the equipment shines", () => {
    let drawn = [0, 0, 0, 0];
    const renderer = {
      getClearAlpha: () => 1,
      readRenderTargetPixels: (...read: unknown[]) => (read[5] as Uint8Array).set(drawn),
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
  });
});
