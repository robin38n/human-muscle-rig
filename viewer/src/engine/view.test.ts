import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createView } from "./view";

// What the renderer is asked to draw; there is no GPU here.
const draws: { camera: THREE.Camera; position: number[]; aspect: number; viewport: number[]; scissor: boolean }[] = [];
const scissors: boolean[] = [];

vi.mock("three", async (importOriginal) => {
  const three = await importOriginal<typeof import("three")>();
  class WebGLRenderer {
    #size = new three.Vector2();
    #viewport = [0, 0, 0, 0];
    #scissor = false;
    setPixelRatio() {}
    setSize(w: number, h: number) {
      this.#size.set(w, h);
    }
    getSize(target: THREE.Vector2) {
      return target.copy(this.#size);
    }
    setViewport(...v: number[]) {
      this.#viewport = v;
    }
    setScissor() {}
    setScissorTest(on: boolean) {
      this.#scissor = on;
      scissors.push(on);
    }
    render(_scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
      draws.push({
        camera,
        position: camera.position.toArray(),
        aspect: camera.aspect,
        viewport: this.#viewport,
        scissor: this.#scissor,
      });
    }
  }
  return { ...three, WebGLRenderer };
});

beforeEach(() => {
  draws.length = 0;
  scissors.length = 0;
  vi.stubGlobal("window", { devicePixelRatio: 1 });
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
    },
  );
});
afterEach(() => vi.unstubAllGlobals());

function canvas(width: number, height: number) {
  const element = { addEventListener() {}, removeEventListener() {} };
  return {
    clientWidth: width,
    clientHeight: height,
    width,
    height,
    style: {},
    ownerDocument: element,
    getBoundingClientRect: () => ({ left: 0, top: 0, width, height }),
    ...element,
  } as unknown as HTMLCanvasElement;
}

const TARGET = new THREE.Vector3(0, 0.88, 0); // the camera looks here from the start

describe("the view with two panes", () => {
  it("draws once over the whole canvas, as before", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.render();
    expect(draws).toHaveLength(1);
    expect(scissors).toEqual([]);
    expect(draws[0].aspect).toBeCloseTo(1000 / 800);
  });

  it("draws the same camera in both halves, each in its own rectangle", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.split(true);
    const order: number[] = [];
    view.render((pane) => order.push(pane));
    expect(order).toEqual([0, 1]);
    expect(draws.map((d) => d.viewport)).toEqual([
      [0, 0, 500, 800],
      [500, 0, 500, 800],
    ]);
    expect(draws.every((d) => d.scissor)).toBe(true);
    expect(scissors).toEqual([true, false]); // only while the panes are drawn
    expect(draws[0].camera).toBe(draws[1].camera);
    expect(draws[0].aspect).toBeCloseTo(500 / 800); // the cameras take the aspect of a half
  });

  it("moves both halves with the one camera", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.split(true);
    view.render();
    view.setCamera({ type: "perspective", position: [3, 1, 2], target: [0, 1, 0], fov: 35 });
    view.render();
    for (const d of draws.slice(2)) d.position.forEach((c, k) => expect(c).toBeCloseTo([3, 1, 2][k]));
    expect(draws[2].position).toEqual(draws[3].position);
    expect(draws[0].position).not.toEqual([3, 1, 2]);
  });

  it("stacks the halves, the full model on top, on a narrow stage", () => {
    const view = createView(canvas(300, 800), new THREE.Scene());
    view.split(true);
    view.render();
    expect(draws.map((d) => d.viewport)).toEqual([
      [0, 400, 300, 400], // from the bottom: the first pane is the upper one
      [0, 0, 300, 400],
    ]);
    expect(view.paneAt(100, 100)).toBe(0);
    expect(view.paneAt(100, 700)).toBe(1);
  });

  it("projects, picks and casts rays in the pane asked", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.split(true);
    expect(view.paneAt(100, 100)).toBe(0);
    expect(view.paneAt(900, 100)).toBe(1);
    expect(view.pixel(900, 100)).toEqual({ x: 400, y: 100, width: 500, height: 800 });
    expect(view.pixel(100, 100, 1)).toEqual({ x: -400, y: 100, width: 500, height: 800 }); // a drag may leave its pane
    // the same point lies at the middle of each half
    const [left] = view.project([TARGET], 0);
    const [right] = view.project([TARGET], 1);
    expect(left[0]).toBeCloseTo(250);
    expect(right[0]).toBeCloseTo(750);
    expect(left[1]).toBeCloseTo(400);
    expect(right[1]).toBeCloseTo(400);
    // and a ray through the middle of either goes to it
    for (const [x, pane] of [
      [250, 0],
      [750, 1],
    ] as const) {
      const { origin, direction } = view.ray(x, 400, pane);
      const at = origin.clone().add(direction.clone().multiplyScalar(origin.distanceTo(TARGET)));
      expect(at.distanceTo(TARGET)).toBeLessThan(1e-6);
    }
  });

  it("is one pane again when unsplit", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.split(true);
    view.split(false);
    view.render();
    expect(draws).toHaveLength(1);
    expect(draws[0].aspect).toBeCloseTo(1000 / 800);
    expect(view.panes()).toHaveLength(1);
  });
});
