import { describe, expect, it } from "vitest";
import { HOLD_DELAY, HOLD_RATE, Hold, KeyHold, holds, share } from "./hold";
import { type CameraAction, ORBIT_STEP, ZOOM_STEP } from "./navigate";

// a clock whose frames run when the test says, every 16 ms
function testClock() {
  let now = 0;
  let next: (() => void) | null = null;
  return {
    clock: {
      now: () => now,
      frame: (run: () => void) => ((next = run), 1),
      cancel: () => (next = null),
    },
    run(ms: number) {
      for (const end = now + ms; now < end;) {
        now = Math.min(now + 16, end);
        const run = next;
        next = null;
        run?.();
      }
    },
    get pending() {
      return next !== null;
    },
  };
}

const orbit: CameraAction = { kind: "orbit", left: ORBIT_STEP, up: 0 };
const pan: CameraAction = { kind: "pan", right: -1, up: 0, unit: "step" };
const zoom: CameraAction = { kind: "zoom", factor: ZOOM_STEP };
// the orbit an action list adds up to, in steps
const turned = (acts: CameraAction[]) =>
  acts.reduce((sum, a) => sum + (a.kind === "orbit" ? a.left : 0), 0) / ORBIT_STEP;

describe("holding a press", () => {
  it("steps once on a tap", () => {
    const t = testClock();
    const acts: CameraAction[] = [];
    const hold = new Hold((a) => acts.push(a), t.clock);
    hold.press(orbit);
    t.run(HOLD_DELAY - 50);
    hold.release();
    t.run(1000);
    expect(acts).toEqual([orbit]);
    expect(t.pending).toBe(false);
  });

  it("moves on at a steady speed while held, whatever the frame rate", () => {
    const t = testClock();
    const acts: CameraAction[] = [];
    const hold = new Hold((a) => acts.push(a), t.clock);
    hold.press(orbit);
    t.run(HOLD_DELAY + 1000);
    expect(turned(acts)).toBeCloseTo(1 + HOLD_RATE.orbit, 1);
    t.run(500);
    expect(turned(acts)).toBeCloseTo(1 + HOLD_RATE.orbit * 1.5, 1);
    hold.release();
    const before = acts.length;
    t.run(500);
    expect(acts.length).toBe(before);
    expect(hold.moving).toBe(false);
  });

  it("zooms by a steady factor a second", () => {
    const t = testClock();
    let factor = 1;
    const hold = new Hold((a) => a.kind === "zoom" && (factor *= a.factor), t.clock);
    hold.press(zoom);
    t.run(HOLD_DELAY + 1000);
    expect(Math.log(factor) / Math.log(ZOOM_STEP)).toBeCloseTo(1 + HOLD_RATE.zoom, 1);
  });

  it("does not jump after a stalled frame", () => {
    const t = testClock();
    const acts: CameraAction[] = [];
    const hold = new Hold((a) => acts.push(a), t.clock);
    hold.press(orbit);
    t.run(HOLD_DELAY + 16);
    const before = turned(acts);
    // one frame five seconds late
    t.clock.now = (() => {
      const late = t.clock.now() + 5000;
      return () => late;
    })();
    t.run(16);
    expect(turned(acts) - before).toBeLessThanOrEqual(HOLD_RATE.orbit * 0.1 + 1e-9);
  });

  it("steps presets, fit and reset once and never moves on", () => {
    const t = testClock();
    const acts: CameraAction[] = [];
    const hold = new Hold((a) => acts.push(a), t.clock);
    hold.press({ kind: "preset", preset: "back" });
    t.run(2000);
    expect(acts).toEqual([{ kind: "preset", preset: "back" }]);
    expect(hold.moving).toBe(false);
    expect(holds({ kind: "reset" })).toBe(false);
    expect(holds({ kind: "frame" })).toBe(false);
  });

  it("takes shares of a step", () => {
    expect(share({ kind: "orbit", left: 2, up: -1 }, 0.5)).toEqual({ kind: "orbit", left: 1, up: -0.5 });
    expect(share({ kind: "pan", right: 1, up: 0, unit: "step" }, 0.25)).toEqual({
      kind: "pan",
      right: 0.25,
      up: 0,
      unit: "step",
    });
    expect((share({ kind: "zoom", factor: 4, at: { x: 1, y: 2 } }, 0.5) as { factor: number }).factor).toBe(2);
  });
});

describe("holding a camera key", () => {
  const setup = () => {
    const t = testClock();
    const acts: CameraAction[] = [];
    const keys = new KeyHold(new Hold((a) => acts.push(a), t.clock));
    return { t, acts, keys };
  };

  it("takes the first press and swallows the key's repeat until it is let go", () => {
    const { t, acts, keys } = setup();
    expect(keys.down("ArrowLeft", orbit, null, false)).toBe(true);
    t.run(100);
    expect(keys.down("ArrowLeft", orbit, null, true)).toBe(true);
    expect(keys.down("ArrowLeft", orbit, null, true)).toBe(true);
    expect(acts).toEqual([orbit]); // the repeats added nothing
    keys.up("ArrowLeft", "ArrowLeft");
    t.run(1000);
    expect(acts).toEqual([orbit]);
  });

  it("stops when the modifier is let go, and still swallows the arrow until its keyup", () => {
    const { t, acts, keys } = setup();
    keys.down("ArrowLeft", pan, "Shift", false);
    t.run(HOLD_DELAY + 200);
    keys.up("ShiftLeft", "Shift");
    const n = acts.length;
    t.run(500);
    expect(acts.length).toBe(n);
    // the arrow's repeat, now without Shift, is a plain arrow: still the hold's, so the figure does not turn
    expect(keys.down("ArrowLeft", orbit, null, true)).toBe(true);
    t.run(500);
    expect(acts.length).toBe(n);
    keys.up("ArrowLeft", "ArrowLeft");
    keys.down("ArrowLeft", orbit, null, false);
    expect(acts.at(-1)).toEqual(orbit);
  });

  it("goes on when a modifier it does not move with is let go", () => {
    const { t, acts, keys } = setup();
    keys.down("ArrowLeft", orbit, null, false);
    t.run(HOLD_DELAY + 200);
    for (const key of ["Shift", "Alt"]) keys.up(`${key}Left`, key);
    const before = turned(acts);
    t.run(500);
    expect(turned(acts) - before).toBeCloseTo(HOLD_RATE.orbit / 2, 1);
  });

  it("leaves keys that do not hold to others", () => {
    const { acts, keys } = setup();
    expect(keys.down("Digit2", { kind: "preset", preset: "back" }, null, false)).toBe(false);
    expect(keys.down("PageDown", null, null, false)).toBe(false);
    expect(acts).toEqual([]);
  });

  it("waits for a fresh press of a key held before the stage had focus", () => {
    const { acts, keys } = setup();
    expect(keys.down("Equal", zoom, null, true)).toBe(true);
    expect(acts).toEqual([]);
  });

  it("stops on clear, as when focus leaves or the window loses it", () => {
    const { t, acts, keys } = setup();
    keys.down("Minus", { kind: "zoom", factor: 1 / ZOOM_STEP }, null, false);
    t.run(HOLD_DELAY + 100);
    keys.clear();
    const n = acts.length;
    t.run(500);
    expect(acts.length).toBe(n);
    expect(keys.down("Minus", { kind: "zoom", factor: 1 / ZOOM_STEP }, null, false)).toBe(true);
  });

  it("a second key held takes over from the first", () => {
    const { t, acts, keys } = setup();
    keys.down("ArrowLeft", orbit, null, false);
    t.run(HOLD_DELAY + 100);
    const up: CameraAction = { kind: "orbit", left: 0, up: ORBIT_STEP };
    keys.down("ArrowUp", up, null, false);
    expect(acts.at(-1)).toEqual(up);
    keys.up("ArrowLeft", "ArrowLeft"); // the first let go: the second goes on
    t.run(HOLD_DELAY + 100);
    expect(acts.at(-1)!.kind === "orbit" && (acts.at(-1) as { up: number }).up > 0).toBe(true);
    keys.up("ArrowUp", "ArrowUp");
    const n = acts.length;
    t.run(300);
    expect(acts.length).toBe(n);
  });
});
