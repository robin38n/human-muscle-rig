import { describe, expect, it } from "vitest";
import { Fold } from "./fold";

describe("the rail's fold", () => {
  it("is open at the first visit and remembers what the window leaves it as", () => {
    const kept: boolean[] = [];
    const fold = new Fold(true, (open) => kept.push(open));
    expect(fold.open).toBe(true);
    fold.toggle();
    expect(fold.open).toBe(false);
    fold.set(false); // no change, nothing to keep
    fold.toggle();
    expect(kept).toEqual([false, true]);
    expect(new Fold(false).open).toBe(false); // folded last time
  });

  it("starts folded in full screen, without touching the window's choice, which comes back on leaving", () => {
    const kept: boolean[] = [];
    const fold = new Fold(true, (open) => kept.push(open));
    fold.fullScreen(true);
    expect(fold.open).toBe(false);
    fold.toggle(); // unfolded in full screen
    expect(fold.open).toBe(true);
    fold.fullScreen(true); // told again while in it: stays as it is
    expect(fold.open).toBe(true);
    fold.fullScreen(false);
    expect(fold.open).toBe(true);
    expect(kept).toEqual([]); // full screen keeps nothing

    fold.toggle(); // folded in the window, then full screen and back
    fold.fullScreen(true);
    fold.toggle();
    fold.fullScreen(false);
    expect(fold.open).toBe(false);
    fold.fullScreen(true); // folded again at the next entry
    expect(fold.open).toBe(false);
    expect(kept).toEqual([false]);
  });
});
