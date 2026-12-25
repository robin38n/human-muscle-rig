import { describe, expect, it, vi } from "vitest";
import { fill, ribRate, shownShare } from "./progress";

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

  it("tells the work itself and shows its own share, with the ribs at their speed or still", () => {
    const run = { updatePlaybackRate: vi.fn() };
    const drawn = (runs: unknown[]) => {
      const bar = { style: { width: "" }, firstElementChild: { getAnimations: () => runs } };
      const track = { firstElementChild: bar, setAttribute: vi.fn() };
      fill(track as unknown as HTMLElement, 0.504);
      expect(track.setAttribute).toHaveBeenCalledWith("aria-valuenow", "50");
      return parseFloat(bar.style.width);
    };
    expect(drawn([run])).toBeCloseTo(100 * shownShare(0.504));
    expect(run.updatePlaybackRate).toHaveBeenCalledWith(ribRate(0.504));
    expect(drawn([])).toBeCloseTo(100 * shownShare(0.504)); // where motion is to be reduced
  });

  it("runs its ribs back slower as it fills, to a third", () => {
    expect(ribRate(0)).toBeCloseTo(1 - (2 / 3) * shownShare(0), 9);
    expect(ribRate(1)).toBeCloseTo(1 / 3, 9);
    expect(ribRate(0.6)).toBeLessThan(ribRate(0.3));
  });
});
