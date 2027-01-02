import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { Meta } from "./meta";
import type { Model } from "./model";
import { createPicker } from "./pick";

const meta = { palette: { width: 8, height: 2, cells: 4, cellPixels: 2 } } as Meta;

describe("the picker", () => {
  let drawn = [0, 0, 0, 0];
  const renderer = {
    getClearAlpha: () => 1,
    readRenderTargetPixels: (...read: unknown[]) => (read[5] as Uint8Array).set(drawn),
    readRenderTargetPixelsAsync: async (...read: unknown[]) => (read[5] as Uint8Array).set(drawn),
    ...Object.fromEntries(
      ["getClearColor", "setRenderTarget", "setClearColor", "clear", "render"].map((k) => [k, vi.fn()]),
    ),
  } as unknown as THREE.WebGLRenderer;
  const scene = new THREE.Scene();
  const picker = createPicker(renderer, scene, { layers: {} } as Model, meta);

  it("finds the cell drawn at a pixel, and none in the background", async () => {
    const found = (...pixel: number[]) => {
      drawn = pixel;
      return picker.cell(new THREE.PerspectiveCamera(), 0, 0, 10, 10);
    };
    expect(found(3, 0, 255, 255)).toBe(3);
    expect(found(0, 0, 0, 0)).toBeNull();
    drawn = [2, 0, 255, 255];
    expect(await picker.cellSoon(new THREE.PerspectiveCamera(), 0, 0, 10, 10)).toBe(2);
  });

  it("sends what can be picked to the card only where that has changed", () => {
    const palette = new THREE.DataTexture(new Uint8Array(4 * 8 * 2).fill(255), 8, 2);
    const sent = vi.spyOn(THREE.Texture.prototype, "needsUpdate", "set");
    const times = () => (picker.sync(palette), sent.mock.calls.length);
    expect([times(), times()]).toEqual([0, 0]);
    palette.image.data![7] = 0;
    expect([times(), times()]).toEqual([1, 1]);
    sent.mockRestore();
  });

  it("counts how much is seen of some cells through each camera", () => {
    const cameras = [1, 2, 3].map(() => new THREE.PerspectiveCamera());
    const seen: THREE.Camera[] = [];
    const renderer = {
      getClearAlpha: () => 1,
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

  it("takes no equipment for a cell, however it shines: it is drawn black, and is as it was after that", () => {
    const steel = new THREE.MeshStandardMaterial({ metalness: 1 });
    const bar = new THREE.Mesh<THREE.BufferGeometry, THREE.Material>(new THREE.BoxGeometry(), steel);
    scene.add(new THREE.Group().add(bar));
    let used: THREE.Material | undefined;
    vi.mocked(renderer.render).mockImplementation(() => void (used = bar.material));
    picker.cell(new THREE.PerspectiveCamera(), 0, 0, 10, 10);
    expect(used).toMatchObject({ type: "MeshBasicMaterial", color: new THREE.Color(0x000000) });
    expect(bar.material).toBe(steel);
  });
});
