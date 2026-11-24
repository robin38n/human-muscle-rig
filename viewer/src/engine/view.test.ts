import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type CameraState, createView } from "./view";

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

// How far out the box reaches in a pane as the camera shows it: the largest |ndc| of its corners (1 = the edge).
function extent(view: ReturnType<typeof createView>, box: THREE.Box3) {
  const [pane] = view.panes();
  let most = 0;
  for (let i = 0; i < 8; i++) {
    const corner = new THREE.Vector3(
      i & 1 ? box.max.x : box.min.x,
      i & 2 ? box.max.y : box.min.y,
      i & 4 ? box.max.z : box.min.z,
    );
    const [x, y] = view.project([corner])[0];
    most = Math.max(most, Math.abs(x / (pane.width / 2) - 1), Math.abs(y / (pane.height / 2) - 1));
  }
  return most;
}

const WIDE = new THREE.Box3(new THREE.Vector3(-1, 0, -0.2), new THREE.Vector3(1, 1.8, 0.2)); // arms out
const NARROW = new THREE.Box3(new THREE.Vector3(-0.3, 0, -0.2), new THREE.Vector3(0.3, 1.8, 0.2));
const distance = (c: { position: number[]; target: number[] }) =>
  new THREE.Vector3(...c.position).distanceTo(new THREE.Vector3(...c.target));

describe("fitting the camera to the panes", () => {
  const start = (width: number, height: number, box: THREE.Box3) => {
    const view = createView(canvas(width, height), new THREE.Scene());
    view.setBounds(() => box);
    view.reset(box); // framed for the whole stage, as the visitor finds it
    return view;
  };

  it("backs a wide figure off along the view direction until it lies inside each pane", () => {
    const view = start(1000, 800, WIDE);
    const before = view.camera();
    expect(extent(view, WIDE)).toBeLessThan(1);
    view.split(true);
    expect(extent(view, WIDE)).toBeGreaterThan(1); // cut at the sides of a half
    view.fitBack();
    const after = view.camera();
    expect(extent(view, WIDE)).toBeCloseTo(1 / 1.05, 2); // just far enough
    expect(after.target).toEqual(before.target);
    const direction = (c: typeof before) =>
      new THREE.Vector3(...c.position).sub(new THREE.Vector3(...c.target)).normalize();
    expect(direction(after).distanceTo(direction(before))).toBeLessThan(1e-9);
    expect(distance(after)).toBeGreaterThan(distance(before));
  });

  it("leaves a figure that fits, and never moves closer", () => {
    const view = start(1000, 800, NARROW);
    view.split(true);
    const before = view.camera();
    expect(extent(view, NARROW)).toBeLessThan(1 / 1.05);
    view.fitBack();
    expect(view.camera()).toEqual(before);
  });

  it("leaves a close-up, which the visitor chose to cut", () => {
    const view = start(1000, 800, WIDE);
    view.setCamera({ type: "perspective", position: [0.4, 0.3, 1.5], target: [0, 0.2, 0], fov: 35 }); // the feet
    expect(extent(view, WIDE)).toBeGreaterThan(1); // cut before Compare already
    const closeUp = view.camera();
    view.split(true);
    view.fitBack();
    expect(view.camera()).toEqual(closeUp);
    // and in the stacked panes of a narrow stage
    const element = canvas(300, 400);
    const narrow = createView(element, new THREE.Scene());
    narrow.setBounds(() => WIDE);
    narrow.setCamera({ type: "perspective", position: [0.4, 0.3, 1.5], target: [0, 0.2, 0], fov: 35 });
    narrow.split(true);
    Object.assign(element, { clientWidth: 330, width: 330 });
    narrow.resize(); // side by side
    expect(narrow.camera()).toEqual(closeUp);
  });

  it("backs off again where the panes change from stacked to side by side, and not on other resizes", () => {
    const element = canvas(300, 400);
    const view = createView(element, new THREE.Scene());
    view.setBounds(() => WIDE);
    view.reset(WIDE);
    view.split(true);
    view.fitBack();
    const stacked = view.camera();
    expect(extent(view, WIDE)).toBeLessThanOrEqual(1);
    const resize = (width: number) => {
      Object.assign(element, { clientWidth: width, width });
      view.resize();
    };
    resize(310); // still stacked
    expect(view.camera()).toEqual(stacked);
    resize(330); // side by side: each pane is half as wide, which cuts a wide figure
    expect(extent(view, WIDE)).toBeLessThanOrEqual(1);
    const side = view.camera();
    expect(distance(side)).toBeGreaterThan(distance(stacked));
    resize(300); // stacked again: it fits, the camera stays
    expect(view.camera()).toEqual(side);
  });

  it("shows more by a larger height with an orthographic camera", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setBounds(() => WIDE);
    view.setView({ azimuth: 0, elevation: 0, center: [0, 0.9, 0], height: 2.2 });
    view.split(true);
    view.fitBack();
    expect(view.camera().height).toBeGreaterThan(2.2);
    expect(extent(view, WIDE)).toBeCloseTo(1 / 1.05, 2);
  });

  it("keeps the camera of a state exactly, also in two panes", () => {
    const view = start(1000, 800, WIDE);
    view.split(true);
    const state: CameraState = { type: "perspective", position: [3, 1.5, 4], target: [0, 0.9, 0], fov: 35 };
    view.setCamera(state);
    view.render();
    const { position, target } = view.camera();
    position.forEach((c, i) => expect(c).toBeCloseTo(state.position[i], 9)); // the controls round the last digit
    expect(target).toEqual(state.target);
  });

  it("does nothing without bounds", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    const before = view.camera();
    view.fitBack();
    expect(view.camera()).toEqual(before);
  });
});
