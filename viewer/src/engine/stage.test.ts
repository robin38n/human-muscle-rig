import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CameraAction } from "./navigate";
import { type StageInput, wireStage } from "./stage";

// The canvas and the page as listeners by event type: `send` calls those of one.
function target() {
  const listeners = new Map<string, ((e: unknown) => void)[]>();
  return {
    clientHeight: 600,
    dataset: {} as Record<string, string>,
    setPointerCapture() {},
    focus: vi.fn(),
    addEventListener: (type: string, run: (e: unknown) => void) =>
      void listeners.set(type, [...(listeners.get(type) ?? []), run]),
    send: (type: string, e: object = {}) =>
      listeners
        .get(type)
        ?.forEach((run) => run({ preventDefault() {}, clientX: 200, clientY: 300, timeStamp: 0, ...e })),
  };
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.stubGlobal("window", target());
  vi.stubGlobal("document", target());
  vi.stubGlobal("navigator", { platform: "Win32" });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

function wired(free = () => true) {
  const canvas = target();
  const acts: (CameraAction & { step: boolean })[] = [];
  const asked: unknown[] = []; // clicks and menus
  const over: unknown[] = [];
  const input: StageInput = {
    act: (action, _, step) => void acts.push({ ...action, step }),
    scrollUse: () => "turn",
    free,
    click: ({ x, y }, twice) => void asked.push([twice ? "twice" : "click", x, y]),
    menu: (at) => void asked.push(["menu", at?.x, at?.y]),
    hover: (at) => void over.push(at),
  };
  wireStage(canvas as unknown as HTMLCanvasElement, input);
  // a press at a place, let go at another after `steps` moves
  let time = 0;
  const pointer = (type: string, x: number, y: number, e: object = {}) =>
    canvas.send(type, { ...{ pointerId: 1, pointerType: "mouse", button: 0, clientX: x, clientY: y, timeStamp: time }, ...e }); // prettier-ignore
  const drag = (from: number[], to: number[], e: object = {}, steps = 4) => {
    time += 1000;
    pointer("pointerdown", from[0], from[1], e);
    for (let i = 1; i <= steps; i++) {
      const [x, y] = [0, 1].map((k) => from[k] + ((to[k] - from[k]) * i) / steps);
      pointer("pointermove", x, y, e);
    }
    pointer("pointerup", to[0], to[1], e);
  };
  return { canvas, acts, asked, over, pointer, drag, later: (ms: number) => (time += ms) };
}

describe("the pointer on the stage", () => {
  it("picks where it is pressed and let go in one place, and the view does not move by it", () => {
    const { acts, asked, drag } = wired();
    drag([100, 100], [100, 100]);
    drag([100, 100], [103, 102]); // a hand is not that steady
    expect([asked, acts]).toEqual([[["click", 100, 100], ["click", 100, 100]], []]); // prettier-ignore
  });

  it("tells a second click at once, in the same place", () => {
    const { asked, pointer, later } = wired();
    const click = (x: number) => (pointer("pointerdown", x, 50), pointer("pointerup", x, 50));
    click(50);
    later(200);
    click(52);
    later(200);
    click(52); // a third one begins anew
    later(200);
    click(90); // elsewhere
    later(900);
    click(90); // too late
    expect(asked.map((a) => (a as string[])[0])).toEqual(["click", "twice", "click", "click", "click"]);
  });

  it("turns the figure from where a press leaves its place on, without a jump", () => {
    const { acts, asked, canvas, drag, pointer } = wired();
    drag([100, 100], [160, 100], {}, 6); // 10 px a move: the first one makes it a drag
    expect(asked).toEqual([]);
    expect(acts).toHaveLength(5);
    const whole = acts.reduce((sum, a) => sum + (a.kind === "orbit" ? a.left : NaN), 0);
    expect(whole).toBeCloseTo((2 * Math.PI * 50) / 800);
    pointer("pointerdown", 0, 0);
    pointer("pointermove", 20, 0);
    expect(canvas.dataset.drag).toBe("orbit");
    pointer("pointerup", 20, 0);
    expect(canvas.dataset.drag).toBeUndefined();
  });

  it("moves the picture with the middle or the right button or Shift, and zooms with Ctrl", () => {
    const kinds = (e: object) => {
      const { acts, drag } = wired();
      drag([0, 0], [0, 40], e);
      return new Set(acts.map((a) => a.kind));
    };
    for (const e of [{ button: 1 }, { button: 2 }, { shiftKey: true }]) expect(kinds(e)).toEqual(new Set(["pan"]));
    expect(kinds({ ctrlKey: true })).toEqual(new Set(["zoom"]));
  });

  it("asks for the menu by the right button, a finger that rests or a key, and a Mac's Ctrl click", () => {
    const { asked, canvas, drag, pointer } = wired();
    drag([10, 20], [10, 20], { button: 2 });
    expect(asked).toEqual([["menu", 10, 20]]);
    const finger = { pointerType: "touch" };
    pointer("pointerdown", 30, 40, finger);
    vi.advanceTimersByTime(600);
    pointer("pointerup", 30, 40, finger); // no click after it
    canvas.send("contextmenu", { button: 2 }); // of a right press that began on something else, as a joint's handle
    canvas.send("contextmenu", { button: 0, pointerType: "touch" }); // as Windows sends it for a finger lifted
    canvas.send("contextmenu", { button: -1 }); // by a key
    expect(asked.slice(1)).toEqual([["menu", 30, 40], ["menu", undefined, undefined]]); // prettier-ignore
    vi.stubGlobal("navigator", { platform: "MacIntel" });
    drag([5, 5], [5, 5], { ctrlKey: true });
    expect(asked.at(-1)).toEqual(["menu", 5, 5]);
  });

  it("moves and zooms with two fingers, and does nothing with the one that stays", () => {
    const { acts, asked, pointer } = wired();
    const [one, two] = [1, 2].map((pointerId) => ({ pointerId, pointerType: "touch" }));
    pointer("pointerdown", 100, 100, one);
    pointer("pointerdown", 200, 100, two);
    pointer("pointermove", 300, 100, two); // twice as far apart
    expect(acts.map((a) => a.kind)).toEqual(["pan", "zoom"]);
    expect(acts[0]).toMatchObject({ right: -50, up: 0 });
    expect(acts[1]).toMatchObject({ factor: 2, at: { x: 200, y: 100 }, step: false });
    pointer("pointerup", 300, 100, two);
    pointer("pointermove", 150, 180, one);
    pointer("pointerup", 150, 180, one);
    expect([acts.length, asked]).toEqual([2, []]);
  });

  it("tells where it is while nothing is pressed, and that it left", () => {
    const { over, pointer } = wired();
    pointer("pointermove", 10, 10);
    pointer("pointerdown", 10, 10);
    pointer("pointermove", 11, 10);
    pointer("pointerup", 11, 10);
    pointer("pointermove", 12, 10);
    pointer("pointerleave", 0, 0);
    expect(over).toEqual([{ x: 10, y: 10 }, null, { x: 12, y: 10 }, null]);
  });

  it("leaves the view alone while a handle is dragged", () => {
    const { acts, asked, drag } = wired(() => false);
    drag([0, 0], [50, 0]);
    drag([0, 0], [0, 0]);
    expect([acts, asked]).toEqual([[], []]);
  });

  it("scrolls no page by the middle button, and takes the focus with it", () => {
    const { canvas } = wired();
    const preventDefault = vi.fn();
    canvas.send("mousedown", { button: 1, preventDefault });
    expect([preventDefault.mock.calls.length, canvas.focus.mock.calls.length]).toEqual([1, 1]);
  });
});

describe("a key on the stage", () => {
  it("acts once however long it is held, where it does not move on", () => {
    const { acts, canvas } = wired();
    const press = (e: object) => canvas.send("keydown", { code: "KeyF", key: "f", ...e });
    press({});
    for (let i = 0; i < 5; i++) press({ repeat: true });
    expect(acts).toEqual([{ kind: "frame", step: true }]);
  });

  it("turns the figure while an arrow is held, and moves the picture with Shift, whose end is that of the move", () => {
    vi.stubGlobal("requestAnimationFrame", (run: () => void) => setTimeout(run, 16));
    vi.stubGlobal("cancelAnimationFrame", clearTimeout);
    const { acts, canvas } = wired();
    const right = { code: "ArrowRight", key: "ArrowRight" };
    const kinds = () => [...new Set(acts.splice(0).map((a) => a.kind))];
    canvas.send("keydown", { ...right, shiftKey: true });
    vi.advanceTimersByTime(500);
    expect(kinds()).toEqual(["pan"]);
    canvas.send("keyup", { code: "ShiftLeft", key: "Shift" });
    canvas.send("keydown", { ...right, repeat: true });
    vi.advanceTimersByTime(500);
    expect(kinds()).toEqual([]);
    canvas.send("keyup", right);
    canvas.send("keydown", right);
    canvas.send("keyup", { code: "AltLeft", key: "Alt" }); // of no use to it
    acts.length = 0;
    vi.advanceTimersByTime(500);
    expect(kinds()).toEqual(["orbit"]);
    canvas.send("keyup", right);
    vi.advanceTimersByTime(500);
    expect(kinds()).toEqual([]);
  });
});

describe("the wheel on the stage", () => {
  it("makes a step of a mouse wheel's notch, which the view smooths, and none of a scroll", () => {
    const { acts, canvas } = wired();
    const wheel = (deltaY: number, timeStamp: number) =>
      canvas.send("wheel", { deltaX: 0, deltaY, deltaMode: 0, timeStamp });
    wheel(-100, 0);
    wheel(-3, 5000);
    expect(acts.map((a) => [a.kind, a.step])).toEqual([["zoom", true], ["orbit", false]]); // prettier-ignore
  });

  it("knows a notch on a screen that Windows draws at 150 %", () => {
    vi.stubGlobal("window", Object.assign(target(), { devicePixelRatio: 1.5 }));
    const { acts, canvas } = wired();
    canvas.send("wheel", { deltaX: 0, deltaY: -66.66666793823242, deltaMode: 0 });
    expect(acts).toMatchObject([{ kind: "zoom", factor: Math.exp(0.15), step: true }]);
  });
});

describe("Safari's pinch", () => {
  const pinching = () => {
    const w = wired();
    const pinch = () => {
      w.canvas.send("gesturestart", { scale: 1 });
      w.canvas.send("gesturechange", { scale: 1.5 });
      w.canvas.send("gesturechange", { scale: 3 });
      w.canvas.send("gestureend");
    };
    return { ...w, pinch };
  };

  it("zooms by its scale on a trackpad, where nothing else tells of the fingers", () => {
    const { acts, pinch } = pinching();
    pinch();
    expect(acts).toEqual([1.5, 2].map((factor) => ({ kind: "zoom", factor, at: { x: 200, y: 300 }, step: false })));
  });

  it("is left to the pointers on a touch screen, which follow the fingers, so that it counts once", () => {
    const { acts, pinch, pointer } = pinching();
    for (const pointerId of [1, 2]) pointer("pointerdown", 0, 0, { pointerType: "touch", pointerId });
    pinch();
    expect(acts).toEqual([]);
    pointer("pointerup", 0, 0, { pointerId: 1 });
    pointer("pointercancel", 0, 0, { pointerId: 2 });
    pinch(); // the fingers gone, a trackpad's again
    expect(acts).toHaveLength(2);
  });
});
