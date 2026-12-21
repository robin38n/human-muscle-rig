import { describe, expect, it } from "vitest";
import { sized } from "./phone.svelte";

describe("a phone's sheet", () => {
  const folded = { open: false, tall: false };
  const half = { open: true, tall: false };
  const tall = { open: true, tall: true };

  it("goes a size down with a press on its grabber or a swipe down, in the end folded away", () => {
    expect(sized(tall)).toEqual(half);
    expect(sized(half)).toEqual(folded);
    expect(sized(half, 60)).toEqual(folded);
  });

  it("goes up to its full size with a swipe up", () => {
    expect(sized(half, -60)).toEqual(tall);
    expect(sized(tall, -60)).toEqual(tall);
  });

  it("stays where a finger hardly moved", () => {
    for (const dy of [-10, 0, 10]) expect(sized(half, dy)).toEqual(half);
  });
});
