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

describe("moving the camera by steps", () => {
  const box = new THREE.Box3(new THREE.Vector3(-0.3, 0, -0.2), new THREE.Vector3(0.3, 1.8, 0.2)); // a figure standing

  it("orbits round the target: left takes the camera to its left, up higher, at the same distance", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setCamera({ type: "perspective", position: [0, 0.88, 3], target: [0, 0.88, 0], fov: 35 });
    view.orbit(Math.PI / 2, 0);
    const c = view.camera();
    expect(c.position[0]).toBeCloseTo(-3); // the camera's left when it looked from the front (+Z)
    expect(c.position[2]).toBeCloseTo(0);
    view.orbit(0, Math.PI / 6);
    const after = view.camera();
    const d = new THREE.Vector3(...after.position).sub(TARGET);
    expect(d.length()).toBeCloseTo(3);
    expect(THREE.MathUtils.radToDeg(Math.asin(d.y / d.length()))).toBeCloseTo(30);
    view.orbit(0, Math.PI); // never over the top
    expect(new THREE.Vector3(...view.camera().position).sub(TARGET).normalize().y).toBeLessThan(1);
  });

  it("pans the camera and its target together, in the picture's plane", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setCamera({ type: "perspective", position: [0, 0.88, 3], target: [0, 0.88, 0], fov: 35 });
    view.pan(0.1, -0.2);
    expect(view.camera().position).toEqual([expect.closeTo(0.1), expect.closeTo(0.68), expect.closeTo(3)]);
    expect(view.camera().target).toEqual([expect.closeTo(0.1), expect.closeTo(0.68), expect.closeTo(0)]);
  });

  it("knows how many metres a pixel spans where it looks", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setCamera({ type: "perspective", position: [0, 0.88, 3], target: [0, 0.88, 0], fov: 35 });
    expect(view.perPixel()).toBeCloseTo((2 * 3 * Math.tan(THREE.MathUtils.degToRad(17.5))) / 800);
  });

  it("zooms by a factor, between the nearest and farthest distance", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setCamera({ type: "perspective", position: [0, 0.88, 3], target: [0, 0.88, 0], fov: 35 });
    const distance = () =>
      new THREE.Vector3(...view.camera().position).distanceTo(new THREE.Vector3(...view.camera().target));
    view.zoom(1.5);
    expect(distance()).toBeCloseTo(2);
    view.zoom(100);
    expect(distance()).toBeCloseTo(0.25);
    view.zoom(0.001);
    expect(distance()).toBeCloseTo(12);
    expect(view.controls.minDistance).toBe(0.25);
    expect(view.controls.maxDistance).toBe(12);
  });

  it("keeps the point under the pointer in place, and the target within the figure's box", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setCamera({ type: "perspective", position: [0, 0.88, 3], target: [0, 0.88, 0], fov: 35 });
    view.render(); // the camera's matrices as drawn
    const at = { x: 600, y: 200 };
    const plane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0); // through the target, facing the camera
    const point = view.ray(at.x, at.y).intersectPlane(plane, new THREE.Vector3())!;
    view.zoom(2, at, box);
    const [[x, y]] = view.project([point]);
    expect(x).toBeCloseTo(600, 3);
    expect(y).toBeCloseTo(200, 3);
    // far off to the side: the target stops at the edge of the box, and goes no farther out than it was
    for (let i = 0; i < 10; i++) view.zoom(1.3, { x: 990, y: 400 }, box);
    expect(view.camera().target[0]).toBeLessThanOrEqual(0.3 + 1e-9);
  });

  it("zooms an orthographic view by the height it shows, towards the pointer too", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setView({ azimuth: 0, elevation: 0, center: [0, 0.9, 0], height: 2 });
    view.render();
    const point = view
      .ray(700, 300)
      .intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), new THREE.Vector3())!;
    view.zoom(2, { x: 700, y: 300 });
    expect(view.camera().height).toBeCloseTo(1);
    const [[x, y]] = view.project([point]);
    expect(x).toBeCloseTo(700, 3);
    expect(y).toBeCloseTo(300, 3);
  });

  it("looks from a preset's direction at the box's centre, just far enough that it fits", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.look({ azimuth: 90, elevation: 0 }, box); // from the figure's left (+X)
    const c = view.camera();
    expect(c.target).toEqual([expect.closeTo(0), expect.closeTo(0.9), expect.closeTo(0)]);
    expect(c.position[1]).toBeCloseTo(0.9);
    expect(c.position[2]).toBeCloseTo(0);
    expect(c.position[0]).toBeGreaterThan(2);
    const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(
      (i) => new THREE.Vector3(i & 1 ? 0.3 : -0.3, i & 2 ? 1.8 : 0, i & 4 ? 0.2 : -0.2),
    );
    const points = view.project(corners);
    expect(Math.min(...points.map(([, y]) => y))).toBeGreaterThan(0); // the head is in
    expect(Math.max(...points.map(([, y]) => y))).toBeLessThan(800); // and the feet
    expect(Math.min(...points.map(([, y]) => y))).toBeLessThan(80); // with no more room than the margin
    view.look({ azimuth: 0, elevation: 90 }, box); // from the top: the front at the bottom of the picture
    const [[, front], [, back]] = view.project([new THREE.Vector3(0, 0.9, 0.2), new THREE.Vector3(0, 0.9, -0.2)]);
    expect(front).toBeGreaterThan(back);
  });

  it("starts from the front left, and mirrored from as far on the front right of what it frames", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    const aside = box.clone().translate(new THREE.Vector3(0.5, 0, 0));
    const from = (mirrored: boolean) => {
      view.reset(aside, mirrored);
      const { position, target } = view.camera();
      return position.map((v, i) => v - target[i]);
    };
    const [x, y, z] = from(false);
    expect(x).toBeGreaterThan(0.5);
    expect(from(true)).toEqual([-x, y, z].map((v) => expect.closeTo(v, 9)));
  });

  it("surrounds a figure so that a turn round it keeps it in the pane, with no more room than asked", () => {
    const view = createView(canvas(400, 600), new THREE.Scene()); // a phone's stage, lower than the figure is long
    const lying = [-0.9, 0, 0.9].flatMap((x) => [0.05, 0.35].map((y) => new THREE.Vector3(x, y, 0.1)));
    view.surround(lying, 0.05);
    let room = Infinity; // from what comes nearest to an edge of the pane, over a whole turn
    for (let i = 0; i < 48; i++) {
      for (const [x, y] of view.project(lying)) room = Math.min(room, x, 400 - x, y, 600 - y);
      view.orbit(Math.PI / 24, 0);
    }
    expect(room).toBeGreaterThan(0);
    expect(room).toBeLessThan(20);
    expect(view.camera().target).toEqual([expect.closeTo(0), expect.closeTo(0.2), expect.closeTo(0.1)]);
  });

  it("frames a box from the direction it looks from now", () => {
    const view = createView(canvas(1000, 800), new THREE.Scene());
    view.setCamera({ type: "perspective", position: [3, 0.88, 3], target: [0, 0.88, 0], fov: 35 });
    const hand = new THREE.Box3(new THREE.Vector3(0.5, 0.8, -0.05), new THREE.Vector3(0.7, 1, 0.05));
    view.frame(hand);
    const c = view.camera();
    expect(c.target).toEqual([expect.closeTo(0.6), expect.closeTo(0.9), expect.closeTo(0)]);
    const d = new THREE.Vector3(...c.position).sub(new THREE.Vector3(...c.target));
    expect(d.x).toBeCloseTo(d.z); // still from the front left
    expect(d.length()).toBeLessThan(1);
  });
});
