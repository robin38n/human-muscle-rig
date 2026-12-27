import { expect, it } from "vitest";
import { Pace } from "./pace";

// The page's frames: `still` of them on which nothing is drawn, a sixtieth of a second apart or as told, then `drawn` ones
// that hold up the next for as long as `takes` says, one after the other and again; how often the graphics card is found to
// have fallen behind.
function page({ still = 30, rest = 1 / 60, drawn = 72, takes = [1 / 60], work = 0.002, busy = true }) {
  const pace = new Pace();
  let [behind, now] = [0, 1];
  pace.behind(now, false);
  const frame = (seconds: number, drew: boolean) => {
    pace.end(drew, now + work);
    if (pace.behind((now += seconds), drew && busy)) behind++;
  };
  for (let i = 0; i < still; i++) frame(rest, false);
  for (let i = 0; i < drawn; i++) frame(takes[i % takes.length], true);
  return behind;
}

it("finds a card that leaves out frames, and none that keeps the display's pace", () => {
  expect(page({ takes: [1 / 60] })).toBe(0);
  expect(page({ takes: [1 / 30] })).toBe(3); // judged anew each time
  expect(page({ rest: 1 / 30, takes: [1 / 30] })).toBe(0); // a phone that saves its battery
  expect(page({ rest: 1 / 120, takes: [1 / 60] })).toBe(0); // sixty a second are smooth on any display
  expect(page({ rest: 1 / 120, takes: [1 / 40] })).toBe(3);
});

it("finds one whose frames come in bursts, as measured on a small graphics chip", () => {
  expect(page({ rest: 1 / 180, takes: [0.0444, 0.0055, 0.0055, 0.0389, 0.0445] })).toBe(3);
  expect(page({ rest: 1 / 180, takes: [0.0166, 0.0112, 0.0056] })).toBe(0);
});

it("does not blame the card for the page's own work, nor for a single stop", () => {
  expect(page({ takes: [1 / 20], busy: false })).toBe(0); // between two frames: the card is done long since
  expect(page({ takes: [1 / 30], work: 0.03 })).toBe(0); // within them: the card has only just been asked
  expect(page({ takes: [2, ...Array<number>(23).fill(1 / 60)] })).toBe(0);
});

it("waits until it knows the display's pace", () => {
  expect(page({ still: 0, takes: [1 / 30] })).toBe(0);
});
