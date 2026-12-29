import { describe, expect, it } from "vitest";
import {
  CAMERA_KEYS,
  type KeyLike,
  ORBIT_STEP,
  type WheelLike,
  ZOOM_STEP,
  ariaKeys,
  dragAction,
  dragOf,
  keyAction,
  keyText,
  looksLikeNotch,
  noteOf,
  pinchActions,
  sideOf,
  wheelAction,
  wheelSense,
} from "./navigate";

const key = (k: string, mods: Partial<KeyLike> = {}): KeyLike => ({
  key: k,
  shiftKey: false,
  altKey: false,
  ctrlKey: false,
  metaKey: false,
  ...mods,
});
const wheel = (w: Partial<WheelLike>): WheelLike => ({
  deltaX: 0,
  deltaY: 0,
  deltaMode: 0,
  ctrlKey: false,
  metaKey: false,
  shiftKey: false,
  clientX: 10,
  clientY: 20,
  ...w,
});

describe("camera keys", () => {
  it("orbit with the arrows, 15° a press, the camera's way", () => {
    expect(keyAction(key("ArrowLeft"))).toEqual({ kind: "orbit", left: ORBIT_STEP, up: 0 });
    expect(keyAction(key("ArrowRight"))).toEqual({ kind: "orbit", left: -ORBIT_STEP, up: 0 });
    expect(keyAction(key("ArrowUp"))).toEqual({ kind: "orbit", left: 0, up: ORBIT_STEP });
    expect(keyAction(key("ArrowDown"))).toEqual({ kind: "orbit", left: 0, up: -ORBIT_STEP });
    expect(ORBIT_STEP).toBeCloseTo(Math.PI / 12);
  });

  it("pan with Shift and arrows, a step at a time", () => {
    expect(keyAction(key("ArrowLeft", { shiftKey: true }))).toEqual({ kind: "pan", right: -1, up: 0, unit: "step" });
    expect(keyAction(key("ArrowUp", { shiftKey: true }))).toEqual({ kind: "pan", right: 0, up: 1, unit: "step" });
    expect(keyAction(key("ArrowRight", { shiftKey: true }))).toEqual({ kind: "pan", right: 1, up: 0, unit: "step" });
    expect(keyAction(key("ArrowDown", { shiftKey: true }))).toEqual({ kind: "pan", right: 0, up: -1, unit: "step" });
  });

  it("leave the lists' and the player's keys, and any with Ctrl, Cmd or Option, to others", () => {
    for (const k of ["PageUp", "PageDown", "Home", "End", " ", ",", ".", "?"]) {
      expect(keyAction(key(k)), k).toBeNull();
    }
    expect(keyAction(key("ArrowLeft", { ctrlKey: true, shiftKey: true }))).toBeNull();
    expect(keyAction(key("ArrowLeft", { metaKey: true }))).toBeNull();
    for (const shiftKey of [true, false]) expect(keyAction(key("ArrowLeft", { altKey: true, shiftKey }))).toBeNull();
    expect(keyAction(key("+", { metaKey: true }))).toBeNull();
    expect(keyAction(key("1", { altKey: true }))).toBeNull();
  });

  it("zoom with plus, equals and minus, the keypad's included", () => {
    expect(keyAction(key("+", { shiftKey: true }))).toEqual({ kind: "zoom", factor: ZOOM_STEP });
    expect(keyAction(key("="))).toEqual({ kind: "zoom", factor: ZOOM_STEP });
    expect(keyAction(key("-"))).toEqual({ kind: "zoom", factor: 1 / ZOOM_STEP });
  });

  it("show the six views by 1 to 6, reset by 0, fit by F", () => {
    const presets = ["1", "2", "3", "4", "5", "6"].map((d) => keyAction(key(d)));
    expect(presets).toEqual(
      ["front", "back", "left", "right", "top", "bottom"].map((preset) => ({ kind: "preset", preset })),
    );
    expect(keyAction(key("0"))).toEqual({ kind: "reset" });
    expect(keyAction(key("f"))).toEqual({ kind: "frame" });
    expect(keyAction(key("F", { shiftKey: true }))).toEqual({ kind: "frame" });
    expect(keyAction(key("7"))).toBeNull();
  });

  it("go back to the view before by Shift and Z, and leave Z alone and with Ctrl or Cmd to others", () => {
    expect(keyAction(key("Z", { shiftKey: true }))).toEqual({ kind: "previous" });
    expect(keyAction(key("z"))).toBeNull();
    for (const mod of [{ ctrlKey: true }, { metaKey: true }])
      for (const shiftKey of [true, false]) expect(keyAction(key("z", { ...mod, shiftKey }))).toBeNull();
  });

  it("give every row an id of its own", () => {
    expect(new Set(CAMERA_KEYS.map((r) => r.id)).size).toBe(CAMERA_KEYS.length);
  });

  it("write keys for a Mac, for others and for aria-keyshortcuts", () => {
    expect(keyText("Shift+ArrowLeft", true)).toBe("⇧←");
    expect(keyText("Shift+ArrowLeft", false)).toBe("Shift+←");
    expect(keyText("+", false)).toBe("+");
    expect(keyText("-", true)).toBe("−");
    expect(ariaKeys(["+", "="])).toBe("Plus =");
    expect(ariaKeys(["Shift+ArrowLeft"])).toBe("Shift+ArrowLeft");
  });
});

describe("the wheel", () => {
  const H = 800;

  it("turns by a two-finger scroll, following the fingers: half a turn over the canvas's height", () => {
    const a = wheelAction(wheel({ deltaX: -40, deltaY: 20 }), "turn", false, H);
    expect(a).toEqual({ kind: "orbit", left: (40 * Math.PI) / H, up: (-20 * Math.PI) / H });
  });

  it("zooms by a pinch (wheel with Ctrl) towards the pointer, as far as the fingers spread", () => {
    const a = wheelAction(wheel({ deltaY: -3, ctrlKey: true }), "turn", false, H);
    expect(a).toEqual({ kind: "zoom", factor: Math.exp(0.03), at: { x: 10, y: 20 } });
  });

  it("clamps Ctrl and Cmd with a mouse wheel's large notches", () => {
    const a = wheelAction(wheel({ deltaY: 150, metaKey: true }), "turn", false, H);
    expect(a).toMatchObject({ kind: "zoom", factor: Math.exp(-0.1) });
  });

  it("pans with Shift, following the fingers", () => {
    const a = wheelAction(wheel({ deltaX: 5, deltaY: -7, shiftKey: true }), "turn", false, H);
    expect(a).toEqual({ kind: "pan", right: 5, up: 7, unit: "pixel" });
  });

  it("zooms by a mouse wheel's notch, and by a scroll where the setting says so", () => {
    const notch = wheelAction(wheel({ deltaY: 100 }), "turn", true, H);
    expect(notch).toMatchObject({ kind: "zoom", factor: Math.exp(-0.15), notch: true });
    const scroll = wheelAction(wheel({ deltaY: -25 }), "zoom", false, H);
    expect(scroll).toEqual({ kind: "zoom", factor: Math.exp(0.075), at: { x: 10, y: 20 } });
    expect(wheelAction(wheel({ deltaX: 30 }), "zoom", false, H)).toBeNull();
  });

  it("counts lines and pages in pixels", () => {
    const lines = wheelAction(wheel({ deltaY: 1, deltaMode: 1 }), "turn", false, H);
    expect(lines).toEqual({ kind: "orbit", left: -0, up: (-16 * Math.PI) / H });
  });

  it("comes closer by a slow notch on a Mac too, though that has few pixels, and by a fast one as far as by any", () => {
    const closer = (w: Partial<WheelLike>) => {
      const a = wheelAction(wheel(w), "turn", true, H);
      return a?.kind === "zoom" ? a.factor : NaN;
    };
    expect(closer({ deltaY: -4.000244140625 })).toBeCloseTo(1.05, 2);
    for (const deltaY of [-12.000732421875, -40.00244140625, -100, -66.66666793823242, -100 / 3])
      expect(closer({ deltaY }), `${deltaY}`).toBeCloseTo(Math.exp(0.15));
    expect(closer({ deltaY: -3, deltaMode: 1 })).toBeCloseTo(Math.exp(0.144));
  });

  it("tells a mouse wheel's notch from a trackpad's scroll, at any scale of the screen or the page", () => {
    const mac = 4.000244140625;
    for (const [deltaY, ratio] of [
      ...[1, 2].flatMap((ratio) => [mac, 12.000732421875, 40.00244140625].map((deltaY) => [deltaY, ratio])),
      ...[
        [mac / 1.1, 2.2],
        [66.66666793823242, 1.5],
        [100 / 1.75, 1.75],
        [100 / 1.1, 1.1],
        [100, 1],
        [120, 1],
      ],
    ])
      for (const way of [1, -1])
        expect(looksLikeNotch(wheel({ deltaY: way * deltaY }), ratio), `${deltaY} at ${ratio}`).toBe(true);
    expect(looksLikeNotch(wheel({ deltaY: 3, deltaMode: 1 }))).toBe(true);
    const steps = Array.from({ length: 49 }, (_, i) => i + 1);
    for (const ratio of [1, 1.25, 1.5, 2, 3])
      expect(steps.filter((deltaY) => looksLikeNotch(wheel({ deltaY }), ratio))).toEqual([]);
    for (const w of [{ deltaY: 52.5 }, { deltaY: 0 }, { deltaY: 120, deltaX: 1 }, { deltaY: mac, deltaX: mac }])
      expect(looksLikeNotch(wheel(w))).toBe(false);
  });

  it("tells a notch in lines in Firefox, which gives pixels to a page that reads a delta first", () => {
    let mode: number | undefined;
    const firefox = Object.defineProperties(wheel({}), {
      deltaX: { get: () => ((mode ??= 0), 0) },
      deltaY: { get: () => ((mode ??= 0) ? 3 : 48) },
      deltaMode: { get: () => (mode ??= 1) },
    });
    expect(looksLikeNotch(firefox)).toBe(true);
  });

  it("goes by the first event of a burst", () => {
    const sense = wheelSense(250);
    expect(sense(wheel({ deltaY: 2 }), 0)).toBe(false);
    expect(sense(wheel({ deltaY: 120 }), 16)).toBe(false);
    expect(sense(wheel({ deltaY: 100 }), 1000)).toBe(true);
    expect(sense(wheel({ deltaY: 3 }), 1100)).toBe(true);
    expect(sense(wheel({ deltaY: 100 / 1.5 }), 2000, 1.5)).toBe(true);
  });
});

describe("a drag", () => {
  const plain = { shiftKey: false, ctrlKey: false, metaKey: false };

  it("turns by the first button, moves by the others or Shift, zooms with Ctrl or Cmd", () => {
    expect([0, 1, 2, 3].map((button) => dragOf(button, plain))).toEqual(["orbit", "pan", "pan", null]);
    expect(dragOf(0, { ...plain, shiftKey: true })).toBe("pan");
    expect([dragOf(0, { ...plain, ctrlKey: true }), dragOf(0, { ...plain, metaKey: true })]).toEqual(["zoom", "zoom"]);
  });

  it("takes the figure along: once round over the canvas's height, the picture under the pointer", () => {
    const from = { x: 5, y: 6 };
    const turn = { left: expect.closeTo(Math.PI), up: expect.closeTo(-Math.PI / 4) };
    expect(dragAction("orbit", 400, -100, 800, from)).toEqual({ kind: "orbit", ...turn });
    expect(dragAction("pan", 3, 4, 800, from)).toEqual({ kind: "pan", right: -3, up: 4, unit: "pixel" });
    expect(dragAction("zoom", 0, -100, 800, from)).toEqual({ kind: "zoom", factor: Math.exp(0.6), at: from });
  });

  it("turns as far on a lower canvas as on one of 800 px, by the finger as by a scroll", () => {
    const left = (height: number) => {
      const drag = dragAction("orbit", 100, 0, height, { x: 0, y: 0 });
      const scroll = wheelAction(wheel({ deltaX: -100 }), "turn", false, height);
      return [drag, scroll].map((a) => (a?.kind === "orbit" ? (a.left / Math.PI) * 180 : NaN));
    };
    for (const height of [260, 606, 800]) expect(left(height)).toEqual([expect.closeTo(45), expect.closeTo(22.5)]);
    expect(left(900)).toEqual([expect.closeTo(40), expect.closeTo(20)]);
  });

  it("of two fingers goes with their middle, and closer as they part", () => {
    const [pan, zoom] = pinchActions(
      [{ x: 0, y: 0 }, { x: 10, y: 0 }], // prettier-ignore
      [{ x: 0, y: 4 }, { x: 20, y: 4 }], // prettier-ignore
    );
    expect(pan).toEqual({ kind: "pan", right: -5, up: 4, unit: "pixel" });
    expect(zoom).toEqual({ kind: "zoom", factor: 2, at: { x: 10, y: 4 } });
  });
});

describe("what the live region says", () => {
  it("names the side the camera looks from, and above or below past 30°", () => {
    expect(sideOf(0, 0)).toEqual({ text: "viewFrom", side: "sideFront" });
    expect(sideOf(90, 0)).toEqual({ text: "viewFrom", side: "sideLeft" });
    expect(sideOf(-90, 5)).toEqual({ text: "viewFrom", side: "sideRight" });
    expect(sideOf(180, 0)).toEqual({ text: "viewFrom", side: "sideBack" });
    expect(sideOf(-135, 0)).toEqual({ text: "viewFrom", side: "sideBackRight" });
    expect(sideOf(30, 40)).toEqual({ text: "viewFrom", side: "sideFrontLeft", height: "heightAbove" });
    expect(sideOf(0, 89)).toEqual({ text: "viewFromAbove" });
    expect(sideOf(0, -89)).toEqual({ text: "viewFromBelow" });
  });

  it("says what a zoom, a pan, a reset and a fit did", () => {
    const at = { azimuth: 0, elevation: 0 };
    expect(noteOf({ kind: "zoom", factor: 1.25 }, at)).toEqual({ text: "zoomedIn" });
    expect(noteOf({ kind: "zoom", factor: 0.8 }, at)).toEqual({ text: "zoomedOut" });
    expect(noteOf({ kind: "pan", right: 1, up: 0, unit: "step" }, at)).toEqual({ text: "panned" });
    expect(noteOf({ kind: "reset" }, at)).toEqual({ text: "viewWasReset" });
    expect(noteOf({ kind: "frame" }, at, true)).toEqual({ text: "framedPart" });
    expect(noteOf({ kind: "frame" }, at)).toEqual({ text: "framedFigure" });
    for (const action of [{ kind: "preset", preset: "left" }, { kind: "previous" }] as const)
      expect(noteOf(action, { azimuth: 90, elevation: 0 })).toEqual({ text: "viewFrom", side: "sideLeft" });
  });
});
