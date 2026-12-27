import { expect, it } from "vitest";
import { Pace } from "./pace";

// The page's frames: `still` of them on which nothing is drawn, a sixtieth of a second apart or as told, then `drawn` ones
// that each hold up the next; whether the graphics card is found to have fallen behind on any.
function page({ still = 30, rest = 1 / 60, drawn = 60, takes = 1 / 60, work = 0.002 }) {
  const pace = new Pace();
  let behind = 0;
  const run = (many: number, seconds: number, drew: boolean) => {
    for (let i = 0; i < many; i++) {
      pace.end(drew, work);
      if (pace.behind(seconds)) behind++;
    }
  };
  run(still, rest, false);
  run(drawn, takes, true);
  return behind;
}

it("finds a card that leaves out frames, and none that keeps the display's pace", () => {
  expect(page({ takes: 1 / 60 })).toBe(0);
  expect(page({ takes: 1 / 30 })).toBeGreaterThan(0);
  expect(page({ rest: 1 / 30, takes: 1 / 30 })).toBe(0); // a phone that saves its battery
  expect(page({ rest: 1 / 120, takes: 1 / 60 })).toBe(0); // sixty a second are smooth on any display
  expect(page({ rest: 1 / 120, takes: 1 / 40 })).toBeGreaterThan(0);
});

it("does not blame the card for the page's own work, nor for a few late frames", () => {
  expect(page({ takes: 1 / 30, work: 0.025 })).toBe(0);
  expect(page({ takes: 1 / 5, drawn: 10 })).toBe(0);
});

it("waits until it knows the display's pace", () => {
  expect(page({ still: 0, takes: 1 / 30 })).toBe(0);
});

it("judges the frames after a change anew", () => {
  const pace = new Pace();
  const run = (many: number, seconds: number, drew = true) =>
    Array.from({ length: many }, () => (pace.end(drew, 0), pace.behind(seconds))).filter(Boolean).length;
  run(30, 1 / 60, false);
  expect(run(24, 1 / 20)).toBe(1);
  expect(run(60, 1 / 60)).toBe(0);
});
