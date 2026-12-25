import * as THREE from "three";
import { beforeEach, expect, it, vi } from "vitest";
import { SHADE_LAYER } from "./model";
import { SHADED, createShade } from "./shade";

beforeEach(() => void vi.stubGlobal("matchMedia", () => ({ matches: false })));

// The renderer as the shadow uses it; there is no GPU here.
function made() {
  let [target, alpha] = [null as unknown, 1];
  const color = new THREE.Color(0x123456);
  const drawn: { target: unknown; background: unknown; material: unknown; layer: boolean; at: THREE.Vector3 }[] = [];
  const compiled: { target: unknown; skinned: boolean }[] = [];
  const renderer = {
    compile: (object: THREE.Object3D) => compiled.push({ target, skinned: object instanceof THREE.SkinnedMesh }),
    getClearAlpha: () => alpha,
    getClearColor: (to: THREE.Color) => to.copy(color),
    setClearColor: (to: THREE.ColorRepresentation, a: number) => (color.set(to), (alpha = a)),
    setRenderTarget: (to: unknown) => (target = to),
    render: (scene: THREE.Scene, eye: THREE.Camera) =>
      drawn.push({
        ...{ target, background: scene.background, material: scene.overrideMaterial },
        ...{ layer: eye.layers.isEnabled(SHADE_LAYER), at: eye.position.clone() },
      }),
  };
  const shade = createShade(renderer as never);
  return { shade, drawn, compiled, state: () => ({ target, alpha, color: color.getHex() }) };
}

it("has its programs made before it draws: for the figure, the equipment and the blur", () => {
  const { compiled, drawn, state } = made();
  expect(compiled.map(({ skinned }) => skinned)).toEqual([true, false, false]);
  expect(compiled.every(({ target }) => target)).toBe(true); // as for a picture, not for the canvas
  expect([drawn, state().target]).toEqual([[], null]);
});

it("draws what throws a shadow from below, and leaves the scene and the renderer as they were", () => {
  const { shade, drawn, state } = made();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xffffff);
  const { background } = scene;
  const at = shade.draw(scene, 0.5, -0.25);
  expect(drawn).toHaveLength(3); // the figure, and its picture blurred along and across
  expect(drawn[0]).toMatchObject({ background: null, layer: true });
  expect(drawn[0].material).toBeInstanceOf(THREE.ShaderMaterial);
  expect(drawn[0].at.y).toBeLessThan(0);
  expect(drawn.every((d) => d.target)).toBe(true); // none of it on the canvas
  expect([scene.background, scene.overrideMaterial]).toEqual([background, null]);
  expect(state()).toEqual({ target: null, alpha: 1, color: 0x123456 });
  expect(at).toEqual([expect.closeTo(0.5, 2), expect.closeTo(-0.25, 2)]);
});

it("goes with the figure by whole pixels, so that the edges of the shadow do not crawl", () => {
  const { shade } = made();
  const pixel = (2 * SHADED) / 512;
  for (const x of [0.1, 0.1 + pixel / 3, -1.2345]) {
    const [to] = shade.draw(new THREE.Scene(), x, 0);
    expect(Math.abs(to / pixel - Math.round(to / pixel))).toBeLessThan(1e-9);
    expect(Math.abs(to - x)).toBeLessThanOrEqual(pixel / 2 + 1e-9);
  }
});
