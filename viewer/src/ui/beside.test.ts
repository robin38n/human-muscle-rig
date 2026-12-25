import { describe, expect, it } from "vitest";
import { placeBeside, placeMenu } from "./beside";

// a rail at the stage's top left: its button 36 px square, 4 px inside the rail
const stage = { left: 0, top: 0, right: 1080, bottom: 900 };
const rail = { left: 12, top: 12, right: 56, bottom: 371 };
const button = (top: number) => ({ left: 16, top, right: 52, bottom: top + 36 });

describe("a flyout beside the rail", () => {
  it("opens to the right of the rail, its top in line with its button", () => {
    expect(placeBeside(button(61), rail, stage, { width: 240, height: 120 })).toEqual({ left: 48, top: -4 });
  });

  it("opens to the left of one at the stage's right, and no further than the stage's left", () => {
    const right = { left: 1024, top: 112, right: 1068, bottom: 312 };
    const at = { left: 1028, top: 268, right: 1064, bottom: 304 };
    expect(placeBeside(at, right, stage, { width: 330, height: 320 })).toEqual({
      left: 1024 - 8 - 330 - 1028,
      top: -4,
    });
    expect(placeBeside(at, right, { ...stage, left: 700 }, { width: 330, height: 100 }).left).toBe(712 - 1028);
  });

  it("opens over what lies beside the stage where it would lie on the figure, and the page has room for it", () => {
    const small = { left: 0, top: 0, right: 640, bottom: 420 };
    const right = { left: 584, top: 138, right: 628, bottom: 410 };
    const at = { left: 588, top: 332, right: 624, bottom: 368 };
    const left = (edge?: number, stage = small) =>
      placeBeside(at, right, stage, { width: 277, height: 330 }, stage.bottom, edge).left + at.left;
    expect([left(1000), left(900), left()]).toEqual([636, 299, 299]);
    expect(left(1000, { ...small, left: -400 })).toBe(299); // clear of the figure
  });

  it("moves up where it would pass the stage's foot, and no higher than its top", () => {
    // 300 px tall at a button 600 px down: its foot 12 px above the stage's
    expect(placeBeside(button(600), rail, stage, { width: 240, height: 300 })).toEqual({ left: 48, top: -12 });
    const short = { ...stage, bottom: 240 };
    expect(placeBeside(button(150), rail, short, { width: 240, height: 300 })).toEqual({ left: 48, top: -138 });
  });

  it("leaves the player at the stage's foot in view where there is room, else moves over it", () => {
    const size = { width: 240, height: 300 };
    expect(placeBeside(button(600), rail, stage, size, 846)).toEqual({ left: 48, top: -66 });
    const low = { ...stage, bottom: 360 };
    expect(placeBeside(button(300), rail, low, size, 306)).toEqual(placeBeside(button(300), rail, low, size));
  });

  it("moves over the rail where it would pass the stage's right edge, and no further than its left", () => {
    const narrow = { ...stage, right: 360 };
    expect(placeBeside(button(61), rail, narrow, { width: 320, height: 120 })).toEqual({ left: 12, top: -4 });
    const tiny = { ...stage, right: 300 };
    expect(placeBeside(button(61), rail, tiny, { width: 320, height: 120 }).left).toBe(-4);
  });
});

describe("a menu", () => {
  const size = { width: 220, height: 200 };
  const place = (x: number, y: number) => ({ left: x, top: y, right: x, bottom: y });

  it("opens where it is asked for, and stays in the room it has", () => {
    expect(placeMenu(place(300, 400), stage, size)).toEqual({ left: 302, top: 402 });
    expect(placeMenu(place(1070, 890), stage, size)).toEqual({ left: 852, top: 692 });
    expect(placeMenu(place(5, 5), { ...stage, left: 40, bottom: 120 }, size)).toEqual({ left: 48, top: 8 });
  });

  it("opens under the control that has it, or above it at the room's foot, and never on it", () => {
    const chip = (top: number) => ({ left: 100, top, right: 180, bottom: top + 24 });
    expect(placeMenu(chip(300), stage, size)).toEqual({ left: 102, top: 326 });
    expect(placeMenu(chip(860), stage, size)).toEqual({ left: 102, top: 658 });
    expect(placeMenu(chip(960), stage, size)).toEqual({ left: 102, top: 692 }); // a phone's, below the stage
  });
});
