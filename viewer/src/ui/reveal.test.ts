import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { IDLE, Reveal } from "./reveal";

describe("the bar over the figure", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());
  const make = () => {
    const changes: boolean[] = [];
    return { reveal: new Reveal((on) => changes.push(on)), changes };
  };

  it("shows at first and goes when the pointer has not moved for a while", () => {
    const { reveal, changes } = make();
    expect(reveal.shown).toBe(true);
    vi.advanceTimersByTime(IDLE - 1);
    expect(reveal.shown).toBe(true);
    vi.advanceTimersByTime(1);
    expect(reveal.shown).toBe(false);
    expect(changes).toEqual([false]);
  });

  it("shows while the pointer moves over the stage, and the wait starts again with every move", () => {
    const { reveal } = make();
    vi.advanceTimersByTime(IDLE);
    reveal.moved();
    expect(reveal.shown).toBe(true);
    vi.advanceTimersByTime(IDLE - 100);
    reveal.moved();
    vi.advanceTimersByTime(IDLE - 100);
    expect(reveal.shown).toBe(true);
    vi.advanceTimersByTime(100);
    expect(reveal.shown).toBe(false);
  });

  it("stays while the pointer is over it, and goes a while after it leaves", () => {
    const { reveal } = make();
    reveal.over(true);
    vi.advanceTimersByTime(IDLE * 5);
    expect(reveal.shown).toBe(true);
    reveal.over(false);
    vi.advanceTimersByTime(IDLE - 1);
    expect(reveal.shown).toBe(true);
    vi.advanceTimersByTime(1);
    expect(reveal.shown).toBe(false);
  });

  it("shows and stays while focus is in it, whatever the pointer does", () => {
    const { reveal } = make();
    vi.advanceTimersByTime(IDLE);
    reveal.focus(true);
    expect(reveal.shown).toBe(true);
    vi.advanceTimersByTime(IDLE * 5);
    expect(reveal.shown).toBe(true);
    expect(reveal.dismiss()).toBe(false); // Escape never hides what has focus
    reveal.focus(false);
    vi.advanceTimersByTime(IDLE);
    expect(reveal.shown).toBe(false);
  });

  it("stays while a menu of it is open, also with the pointer away on the figure", () => {
    const { reveal } = make();
    reveal.menu(true);
    vi.advanceTimersByTime(IDLE * 5);
    expect(reveal.shown).toBe(true);
    expect(reveal.dismiss()).toBe(false);
    reveal.menu(false);
    vi.advanceTimersByTime(IDLE);
    expect(reveal.shown).toBe(false);
  });

  it("goes at once on Escape and comes back when the pointer moves", () => {
    const { reveal, changes } = make();
    reveal.moved();
    expect(reveal.dismiss()).toBe(true);
    expect(reveal.shown).toBe(false);
    expect(reveal.dismiss()).toBe(false); // nothing more to dismiss
    reveal.moved();
    expect(reveal.shown).toBe(true);
    expect(changes).toEqual([false, true]);
  });
});
