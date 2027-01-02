import * as THREE from "three";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { blankCanvas } from "../state/harness";
import { shade } from "./occluded";
import { HOME, createView } from "./view";

const draws: { camera: THREE.Camera; position: number[]; aspect: number; viewport: number[]; scissor: boolean }[] = [];
const scissors: boolean[] = [];
let shadows = 0;
const shades: number[][] = [];

beforeEach(() => {
  draws.length = 0;
  scissors.length = 0;
  shadows = 0;
  shades.length = 0;
  vi.stubGlobal("matchMedia", () => ({ matches: false }));
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
    },
  );
});

function made(width: number, height: number, density = 1) {
  let viewport = [0, 0, 0, 0];
  const drawn = (camera: THREE.Camera) => {
    const { aspect } = camera as THREE.PerspectiveCamera;
    draws.push({ camera, position: camera.position.toArray(), aspect, viewport, scissor: scissors.at(-1) ?? false });
  };
  const { canvas, renderer } = blankCanvas(
    ...([width, height, drawn] as const),
    () => shadows++,
    (...size) => shades.push(size),
  );
  const { setViewport } = renderer;
  Object.assign(renderer, {
    setViewport: (...v: Parameters<typeof setViewport>) => (setViewport(...v), (viewport = v as number[])),
    setScissorTest: (on: boolean) => scissors.push(on),
  });
  const view = createView(canvas, new THREE.Scene(), density, renderer);
  const sized = (width: number, height = canvas.clientHeight) => {
    Object.assign(canvas, { clientWidth: width, clientHeight: height, width, height });
    view.resize();
  };
  return Object.assign(view, { sized });
}

const TARGET = new THREE.Vector3(0, 0.88, 0);
const near = (place: number[]) => place.map((x) => expect.closeTo(x, 6));

describe("the view with two panes", () => {
  it("draws once over the whole canvas", () => {
    const view = made(1000, 800);
    view.render();
    expect(draws).toHaveLength(1);
    expect(scissors).toEqual([]);
    expect(draws[0].aspect).toBeCloseTo(1000 / 800);
  });

  it("draws the same camera in both halves, each in its own rectangle", () => {
    const view = made(1000, 800);
    view.split(true);
    const order: number[] = [];
    view.render((pane) => order.push(pane));
    expect(order).toEqual([0, 1]);
    expect(draws.map((d) => d.viewport)).toEqual([
      [0, 0, 500, 800],
      [500, 0, 500, 800],
    ]);
    expect(draws.every((d) => d.scissor)).toBe(true);
    expect(scissors).toEqual([true, false]);
    expect(draws[0].camera).toBe(draws[1].camera);
    expect(draws[0].aspect).toBeCloseTo(500 / 800);
  });

  it("moves both halves with the one camera", () => {
    const view = made(1000, 800);
    view.split(true);
    view.render();
    view.setCamera({ type: "perspective", position: [3, 1, 2], target: [0, 1, 0], fov: 35 });
    view.render();
    for (const d of draws.slice(2)) d.position.forEach((c, k) => expect(c).toBeCloseTo([3, 1, 2][k]));
    expect(draws[2].position).toEqual(draws[3].position);
    expect(draws[0].position).not.toEqual([3, 1, 2]);
  });

  it("looks at its target from the front where a camera is said to be at the target itself", () => {
    const view = made(1000, 800);
    for (const type of ["perspective", "orthographic"] as const) {
      view.setCamera({ type, position: [0, 1, 0], target: [0, 1, 0] });
      const { position, target } = view.camera();
      expect(position.every(Number.isFinite)).toBe(true);
      expect(target).toEqual([0, 1, 0]);
      expect(view.shotView().azimuth).toBeCloseTo(15.9, 1);
    }
  });

  it("stacks the halves, the full model on top, on a narrow stage", () => {
    const view = made(300, 800);
    view.split(true);
    view.render();
    expect(draws.map((d) => d.viewport)).toEqual([
      [0, 400, 300, 400],
      [0, 0, 300, 400],
    ]);
    expect(view.paneAt(100, 100)).toBe(0);
    expect(view.paneAt(100, 700)).toBe(1);
  });

  it("projects, picks and casts rays in the pane asked", () => {
    const view = made(1000, 800);
    view.split(true);
    expect(view.paneAt(100, 100)).toBe(0);
    expect(view.paneAt(900, 100)).toBe(1);
    expect(view.pixel(900, 100)).toEqual({ x: 400, y: 100, width: 500, height: 800 });
    expect(view.pixel(100, 100, 1)).toEqual({ x: -400, y: 100, width: 500, height: 800 });
    const [left] = view.project([TARGET], 0);
    const [right] = view.project([TARGET], 1);
    expect(left[0]).toBeCloseTo(250);
    expect(right[0]).toBeCloseTo(750);
    expect(left[1]).toBeCloseTo(400);
    expect(right[1]).toBeCloseTo(400);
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
    const view = made(1000, 800);
    view.split(true);
    view.split(false);
    view.render();
    expect(draws).toHaveLength(1);
    expect(draws[0].aspect).toBeCloseTo(1000 / 800);
    expect(view.panes()).toHaveLength(1);
  });
});

describe("the shadow on the floor", () => {
  const FLOOR = { theme: "light", floor: "shadow", background: "plain", shading: "baked" } as const;
  const lit = () => {
    const view = made(1000, 800);
    view.setLook(FLOOR);
    const shown = (change?: () => void) => {
      const before = shadows;
      change?.();
      view.render();
      return shadows - before;
    };
    shown();
    return { view, shown };
  };

  it("stays as the view turns, moves, zooms and takes another shape, and is drawn anew with what stands there", () => {
    const { view, shown } = lit();
    for (let i = 1; i <= 10; i++) expect(shown(() => view.look({ azimuth: i, span: 1 + i / 10 }))).toBe(0);
    expect(shown(() => view.setParallel(true))).toBe(0);
    expect(shown(() => view.sized(500))).toBe(0);
    expect(shown(() => (view.state.dirty = true))).toBe(1);
    expect(shown()).toBe(0);
  });

  it("is drawn in every frame for each of two panes, which have a figure each, and once for one again", () => {
    const { view, shown } = lit();
    expect(shown(() => view.split(true))).toBe(2);
    expect(shown(() => view.look({ azimuth: 1 }))).toBe(2);
    expect(shown(() => view.split(false))).toBe(1);
    expect(shown(() => view.look({ azimuth: 2 }))).toBe(0);
  });

  it("is that of what stands there when it comes into sight again", () => {
    const { view, shown } = lit();
    view.look({ elevation: -1.2 });
    expect(shown(() => (view.state.dirty = true))).toBe(0);
    expect(shown(() => view.look({ elevation: 0.3 }))).toBe(1);
  });
});

describe("the shade on the figure", () => {
  const look = (shading: "fine" | "coarse" | "baked") =>
    ({ theme: "light", floor: "off", background: "plain", shading }) as const;
  const after = (change: () => void) => (shades.splice(0), change(), [...shades]);

  it("is worked out for every picture, and not where the baked one shows", () => {
    const view = made(1000, 800);
    expect(after(() => view.render())).toEqual([]);
    view.setLook(look("fine"));
    expect(after(() => (view.render(), view.look({ azimuth: 1 }), view.render()))).toEqual([[1000, 800], [1000, 800]]); // prettier-ignore
    expect(shade.shadeOn.value).toBe(1);
    view.setLook(look("baked"));
    expect(after(() => view.render())).toEqual([]);
    expect(shade.shadeOn.value).toBe(0);
  });

  it("has a value for a CSS pixel however dense the display is, or for four", () => {
    for (const [density, shading, size] of [
      [1, "coarse", [500, 400]],
      [2, "fine", [500, 400]],
      [2, "coarse", [250, 200]],
      [1.25, "fine", [1000, 800]],
    ] as const) {
      const view = made(1000, 800, density);
      view.setLook(look(shading));
      expect(after(() => view.render())).toEqual([size]);
    }
  });

  it("is that of each pane's own figure, where the pane lies", () => {
    const view = made(1000, 800);
    view.setLook(look("fine"));
    view.split(true);
    view.render();
    expect(shades).toEqual([[500, 800], [500, 800]]); // prettier-ignore
    expect(shade.shadePane.value.x).toBe(500);
    view.sized(1001);
    expect(after(() => view.render())).toEqual([[500, 800], [501, 800]]); // prettier-ignore
  });
});

describe("where the view looks", () => {
  it("starts from the front left, a little from above", () => {
    const { position, target } = made(1000, 800).camera();
    const [x, y, z] = position.map((p, i) => p - target[i]);
    expect(x).toBeGreaterThan(0);
    expect(z).toBeGreaterThan(3 * x);
    expect(y).toBeGreaterThan(0);
  });

  it("is there at once, or glides there from what it shows", () => {
    const view = made(1000, 800);
    view.look({ azimuth: 1 });
    view.tick(0);
    expect([view.sight.azimuth, view.shown.azimuth]).toEqual([1, 1]);
    view.look({ azimuth: 2, span: 1 }, 0.5);
    expect([view.sight.azimuth, view.shown.azimuth]).toEqual([2, 1]);
    expect(view.camera().position).not.toEqual(view.state.camera.position.toArray());
    view.tick(10);
    view.tick(10.25);
    expect(view.shown.azimuth).toBeGreaterThan(1.3);
    expect(view.shown.azimuth).toBeLessThan(1.8);
    view.tick(10.6);
    expect(view.shown).toBe(view.sight);
    expect(view.camera().position).toEqual(near(view.state.camera.position.toArray()));
  });

  it("goes along with a change made on a glide, and ends one where the camera is set", () => {
    const view = made(1000, 800);
    view.look({ azimuth: 2 }, 0.5);
    view.tick(1);
    view.tick(1.2);
    const { azimuth } = view.shown;
    view.look({ azimuth: 2.1 });
    expect(view.shown.azimuth).toBeCloseTo(azimuth + 0.1);
    view.setCamera({ type: "perspective", position: [0, 1, 3], target: [0, 1, 0], fov: 35 });
    view.tick(1.3);
    expect(view.shown.azimuth).toBe(0);
    view.look({ azimuth: 2 }, 0.5);
    view.arrive();
    view.tick(1.4);
    expect(view.shown.azimuth).toBe(2);
  });

  it("keeps the nearest and the farthest distance, 0.25 and 12 m", () => {
    const view = made(1000, 800);
    const distance = () => {
      const { position, target } = view.camera();
      return Math.hypot(...position.map((p, i) => p - target[i]));
    };
    view.look({ span: 1e-3 });
    expect(distance()).toBeCloseTo(0.25);
    view.look({ span: 99 });
    expect(distance()).toBeCloseTo(12);
  });

  it("shows more than its sight where it is told to, until told otherwise", () => {
    const view = made(1000, 800);
    const height = () => {
      const [[, top], [, foot]] = view.project([new THREE.Vector3(0, 1.88, 0), new THREE.Vector3(0, -0.12, 0)]);
      return foot - top;
    };
    view.look({ target: TARGET, azimuth: 0, elevation: 0, span: 2 });
    expect(height()).toBeCloseTo(800);
    view.widen(4);
    expect(height()).toBeCloseTo(400);
    expect(view.sight.span).toBe(2);
    view.widen(0);
    expect(height()).toBeCloseTo(800);
  });

  it("is as large without perspective, at the depth looked at", () => {
    const view = made(1000, 800);
    view.look({ target: TARGET, azimuth: 0.4, elevation: 0.2, span: 2 });
    const hand = TARGET.clone().add(new THREE.Vector3(Math.cos(0.4) * 0.5, 0, -Math.sin(0.4) * 0.5));
    const [deep] = view.project([hand]);
    view.setParallel(true);
    expect(view.lens().parallel).toBe(true);
    expect(view.project([hand])[0]).toEqual(near(deep));
    expect(view.camera().type).toBe("orthographic");
    view.setParallel(false);
    expect(view.camera().type).toBe("perspective");
  });

  it("has a camera for another sight, as it would draw that itself, and goes nowhere", () => {
    const sight = { target: new THREE.Vector3(0.1, 1.2, 0), azimuth: 2, elevation: 0.3, span: 0.6 };
    const point = new THREE.Vector3(0.2, 1.1, -0.1);
    for (const parallel of [false, true]) {
      const view = made(1000, 800);
      view.setParallel(parallel);
      const { position } = view.camera();
      const there = point.clone().project(view.cameraOf(sight)).toArray();
      expect(view.camera().position).toEqual(position);
      view.look(sight);
      expect(there).toEqual(near(point.clone().project(view.state.camera).toArray()));
    }
  });

  it("tells when its panes have another shape, and through what they were seen before", () => {
    const view = made(1000, 800);
    const shapes: number[][] = [];
    view.setResized((before) => shapes.push([before.aspect, view.lens().aspect]));
    view.sized(500);
    view.sized(500);
    view.split(true);
    expect(shapes).toEqual([
      [1.25, 0.625],
      [0.625, 0.3125],
    ]);
  });
});

describe("the camera of a state or a shot", () => {
  it("is the one that was recorded, in one pane or two", () => {
    const view = made(1000, 800);
    const state = { type: "perspective", position: [3, 1.5, 4], target: [0, 0.9, 0], fov: 35 } as const;
    for (const split of [false, true]) {
      view.split(split);
      view.setCamera({ ...state, position: [...state.position], target: [...state.target] });
      view.render();
      expect(view.camera()).toEqual({ ...state, position: near([3, 1.5, 4]), target: near([0, 0.9, 0]) });
    }
  });

  it("is orthographic by azimuth, elevation and height, and told so again", () => {
    const view = made(1000, 800);
    const shot = { azimuth: 205, elevation: 12, center: [0, 0.9, 0.1] as [number, number, number], height: 2.2 };
    view.setView(shot);
    view.render();
    expect(draws[0].camera).toBeInstanceOf(THREE.OrthographicCamera);
    const [[, top], [, foot]] = view.project([new THREE.Vector3(0, 2, 0.1), new THREE.Vector3(0, 0, 0.1)]);
    expect(foot - top).toBeCloseTo((800 * 2 * Math.cos(THREE.MathUtils.degToRad(12))) / 2.2);
    expect(view.shotView()).toEqual({ ...shot, azimuth: expect.closeTo(-155), elevation: expect.closeTo(12) });
    view.setCamera(view.camera());
    expect(view.shotView()).toEqual({ ...shot, azimuth: expect.closeTo(-155), elevation: expect.closeTo(12), center: near(shot.center) }); // prettier-ignore
  });

  it("looks from the top with the front at the foot of the picture", () => {
    const view = made(1000, 800);
    view.look({ target: TARGET, azimuth: 0, elevation: Math.PI / 2 });
    const [[, front], [, back]] = view.project([new THREE.Vector3(0, 0.9, 0.2), new THREE.Vector3(0, 0.9, -0.2)]);
    expect(front).toBeGreaterThan(back);
    expect(HOME.elevation).toBeLessThan(0.2);
  });
});

it("draws anew once the graphics card it lost is back", () => {
  const drawn = () => {};
  const { canvas, renderer } = blankCanvas(800, 600, drawn, () => shadows++);
  const into = vi.spyOn(renderer, "setRenderTarget");
  const targets = () => into.mock.calls.flatMap(([target]) => target ?? []);
  const heard = new Map<string, () => void>();
  Object.assign(canvas, { addEventListener: (type: string, run: () => void) => heard.set(type, run) });
  const view = createView(canvas, new THREE.Scene(), 1, renderer);
  view.setLook({ theme: "light", floor: "shadow", background: "plain", shading: "fine" });
  const restored = vi.fn();
  view.setRestored(restored);
  view.render();
  const before = shadows;
  const lost = targets();
  expect(lost).not.toEqual([]);
  into.mockClear();
  heard.get("webglcontextrestored")!();
  expect(restored).toHaveBeenCalledOnce();
  expect(view.state.dirty).toBe(true);
  view.render();
  expect(shadows).toBe(before + 1);
  expect(targets().filter((target) => lost.includes(target))).toEqual([]);
});
