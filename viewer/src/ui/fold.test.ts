import { describe, expect, it } from "vitest";
import { Fold } from "./fold";

describe("the rail's fold", () => {
  it("is open at the first visit and remembers what the window leaves it as", () => {
    const kept: boolean[] = [];
    const fold = new Fold(true, (open) => kept.push(open));
    expect(fold.open).toBe(true);
    fold.toggle();
    expect(fold.open).toBe(false);
    fold.set(false);
    fold.toggle();
    expect(kept).toEqual([false, true]);
    expect(new Fold(false).open).toBe(false);
  });

  it("starts folded in full screen, without touching the window's choice, which comes back on leaving", () => {
    const kept: boolean[] = [];
    const fold = new Fold(true, (open) => kept.push(open));
    fold.fullScreen(true);
    expect(fold.open).toBe(false);
    fold.toggle();
    expect(fold.open).toBe(true);
    fold.fullScreen(true);
    expect(fold.open).toBe(true);
    fold.fullScreen(false);
    expect(fold.open).toBe(true);
    expect(kept).toEqual([]);

    fold.toggle();
    fold.fullScreen(true);
    fold.toggle();
    fold.fullScreen(false);
    expect(fold.open).toBe(false);
    fold.fullScreen(true);
    expect(fold.open).toBe(false);
    expect(kept).toEqual([false]);
  });
});
