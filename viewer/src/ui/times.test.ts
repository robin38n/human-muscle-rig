import { describe, expect, it } from "vitest";
import { refusal, seconds } from "./times";

describe("a time typed", () => {
  it("reads seconds with a point or a comma, and nothing else", () => {
    expect(seconds("1.5")).toBe(1.5);
    expect(seconds(" 2,25 ")).toBe(2.25);
    expect(seconds(".5")).toBe(0.5);
    for (const text of ["", "abc", "1.2.3", "-1", "1 s"]) expect(seconds(text)).toBeNaN();
  });

  it("is refused where it is not a number or another key is at that time, and taken without a word", () => {
    expect(refusal(NaN)).toEqual({ text: "notATime" });
    expect(refusal(1.6, 1.2)).toEqual({ text: "timeTaken", time: "1.60" });
    expect(refusal(1.604, 1.6)).toBeNull();
    expect(refusal(2, 2)).toBeNull();
  });
});
