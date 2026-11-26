import { describe, expect, it } from "vitest";
import { ribRate, shownShare } from "./progress";

describe("the bar of a wait", () => {
  it("fills faster towards the end, never back, and is full when the work is done", () => {
    const shares = Array.from({ length: 101 }, (_, k) => shownShare(k / 100));
    expect(shares[0]).toBeCloseTo(0.1 + 0.9 * 0.0009, 6); // under way when it appears
    expect(shares[100]).toBe(1);
    shares.slice(1).forEach((s, k) => expect(s).toBeGreaterThan(shares[k]));
    expect(shownShare(0.5)).toBeLessThan(0.5); // behind the work at first, catching up at the end
    expect(shownShare(0.9) - shownShare(0.8)).toBeGreaterThan(shownShare(0.2) - shownShare(0.1));
    expect([shownShare(-1), shownShare(2)]).toEqual([shownShare(0), 1]);
  });

  it("runs its ribs back slower as it fills, to a third", () => {
    expect(ribRate(0)).toBeCloseTo(1 - (2 / 3) * shownShare(0), 9);
    expect(ribRate(1)).toBeCloseTo(1 / 3, 9);
    expect(ribRate(0.6)).toBeLessThan(ribRate(0.3));
  });
});
