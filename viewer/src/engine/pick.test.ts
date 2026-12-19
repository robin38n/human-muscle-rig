import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Meta } from "./meta";
import type { Model } from "./model";
import { createPicker } from "./pick";

afterEach(() => vi.restoreAllMocks());

// The picker holds its GPU resources once it has drawn; here it only exists, which is all that dispose needs.
describe("the picker", () => {
  it("lets go of its render target, its id texture and its two materials when asked, not before", () => {
    const meta = { palette: { width: 8, height: 2, cells: 4, cellPixels: 2 } } as Meta;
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
});
