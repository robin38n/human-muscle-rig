import { describe, expect, it } from "vitest";
import { roveTo } from "./roving";

describe("the arrows along the rail", () => {
  it("move to the next and previous item, wrapping at the ends, and Home and End to the ends", () => {
    expect(roveTo("ArrowDown", 0, 8)).toBe(1);
    expect(roveTo("ArrowDown", 7, 8)).toBe(0);
    expect(roveTo("ArrowUp", 3, 8)).toBe(2);
    expect(roveTo("ArrowUp", 0, 8)).toBe(7);
    expect(roveTo("Home", 5, 8)).toBe(0);
    expect(roveTo("End", 2, 8)).toBe(7);
  });

  it("leave other keys alone: Left and Right, Enter, Space, Tab", () => {
    for (const key of ["ArrowLeft", "ArrowRight", "Enter", " ", "Tab", "Escape"]) expect(roveTo(key, 2, 8)).toBeNull();
  });
});
