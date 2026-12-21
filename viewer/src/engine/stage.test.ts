import { beforeEach, afterEach, describe, expect, it, vi } from "vitest";
import type { CameraAction } from "./navigate";
import { wireStage } from "./stage";

// The canvas and the page as listeners by event type: `send` calls those of one.
function target() {
  const listeners = new Map<string, ((e: unknown) => void)[]>();
  return {
    addEventListener: (type: string, run: (e: unknown) => void) =>
      void listeners.set(type, [...(listeners.get(type) ?? []), run]),
    send: (type: string, e: object = {}) =>
      listeners.get(type)?.forEach((run) => run({ preventDefault() {}, clientX: 200, clientY: 300, ...e })),
  };
}

beforeEach(() => {
  vi.stubGlobal("window", target());
  vi.stubGlobal("document", target());
});
afterEach(() => vi.unstubAllGlobals());

describe("Safari's pinch", () => {
  const wired = () => {
    const canvas = target();
    const acts: CameraAction[] = [];
    wireStage(canvas as unknown as HTMLCanvasElement, {
      act: (action) => void acts.push(action),
      scrollUse: () => "turn",
      free: () => true,
    });
    const pinch = () => {
      canvas.send("gesturestart", { scale: 1 });
      canvas.send("gesturechange", { scale: 1.5 });
      canvas.send("gesturechange", { scale: 3 });
      canvas.send("gestureend");
    };
    return { canvas, acts, pinch };
  };

  it("zooms by its scale on a trackpad, where nothing else tells of the fingers", () => {
    const { acts, pinch } = wired();
    pinch();
    expect(acts).toEqual([1.5, 2].map((factor) => ({ kind: "zoom", factor, at: { x: 200, y: 300 } })));
  });

  it("is left to the orbit controls on a touch screen, which follow the fingers, so that it counts once", () => {
    const { canvas, acts, pinch } = wired();
    for (const pointerId of [1, 2]) canvas.send("pointerdown", { pointerType: "touch", pointerId });
    pinch();
    expect(acts).toEqual([]);
    canvas.send("pointerup", { pointerId: 1 });
    canvas.send("pointercancel", { pointerId: 2 });
    pinch(); // the fingers gone, a trackpad's again
    expect(acts).toHaveLength(2);
  });
});
