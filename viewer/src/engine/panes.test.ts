import { describe, expect, it } from "vitest";
import { STACK_BELOW, paneAt, panesOf } from "./panes";

describe("the panes of the stage", () => {
  it("is one pane over the whole canvas, unless split", () => {
    expect(panesOf(1000, 800, false)).toEqual([{ x: 0, y: 0, width: 1000, height: 800 }]);
  });

  it("splits into two halves side by side that cover the canvas", () => {
    expect(panesOf(1000, 800, true)).toEqual([
      { x: 0, y: 0, width: 500, height: 800 },
      { x: 500, y: 0, width: 500, height: 800 },
    ]);
    const [a, b] = panesOf(1001, 800, true); // an odd width loses no pixel
    expect(a.width + b.width).toBe(1001);
    expect(b.x).toBe(a.width);
  });

  it("stacks them, the full model on top, on a narrow stage", () => {
    expect(panesOf(STACK_BELOW, 600, true).map((p) => p.x)).toEqual([0, STACK_BELOW / 2]);
    expect(panesOf(STACK_BELOW - 1, 600, true)).toEqual([
      { x: 0, y: 0, width: STACK_BELOW - 1, height: 300 },
      { x: 0, y: 300, width: STACK_BELOW - 1, height: 300 },
    ]);
  });

  it("finds the pane under a position, the nearest outside the canvas", () => {
    const side = panesOf(1000, 800, true);
    expect([paneAt(side, 10, 10), paneAt(side, 499, 700), paneAt(side, 500, 0), paneAt(side, 2000, 2000)]).toEqual([
      0, 0, 1, 1,
    ]);
    const stacked = panesOf(300, 800, true);
    expect([paneAt(stacked, 10, 399), paneAt(stacked, 10, 400), paneAt(stacked, 10, -5)]).toEqual([0, 1, 0]);
    expect(paneAt(panesOf(300, 800, false), 100, 700)).toBe(0);
  });
});
