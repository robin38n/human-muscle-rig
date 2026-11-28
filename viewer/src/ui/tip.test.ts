import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { placeTip, tipParts } from "./tip";

const view = { width: 1440, height: 900 };
const size = { width: 120, height: 26 };
const control = (left: number, top: number, width = 28, height = 28) => ({
  left,
  top,
  right: left + width,
  bottom: top + height,
});

describe("where a hint goes", () => {
  it("centred above its control, clear of it", () => {
    expect(placeTip(control(500, 400), size, view)).toEqual({ left: 454, top: 368, above: true });
  });

  it("below it where the window's top is too near", () => {
    expect(placeTip(control(500, 20), size, view)).toEqual({ left: 454, top: 54, above: false });
  });

  it("inside the window from side to side", () => {
    expect(placeTip(control(1400, 400), size, view).left).toBe(1440 - 8 - 120);
    expect(placeTip(control(2, 400), size, view).left).toBe(8);
  });

  it("where neither side has room, on the side with more, inside the window", () => {
    const short = { width: 400, height: 60 };
    const at = placeTip(control(100, 10, 28, 30), size, short);
    expect(at.above).toBe(false);
    expect(at.top).toBe(60 - 8 - 26);
  });
});

describe("a hint's parts", () => {
  it("is a name, a note or both, and nothing where empty", () => {
    expect(tipParts("Close")).toEqual({ name: "Close" });
    expect(tipParts({ note: "Saves the file" })).toEqual({ note: "Saves the file" });
    expect(tipParts({ name: "Earlier", note: "Swap" })).toEqual({ name: "Earlier", note: "Swap" });
    expect(tipParts({ note: "" })).toEqual({});
    expect(tipParts(null)).toEqual({});
  });
});

describe("the interface", () => {
  it("gives no control a native title, which the keyboard never shows: hints go through ui/tip.ts", () => {
    const src = join(fileURLToPath(import.meta.url), "../..");
    const files = readdirSync(src, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".svelte"));
    expect(files.length).toBeGreaterThan(30);
    const titled = files.filter((f) => /\stitle=/.test(readFileSync(join(src, f), "utf8")));
    expect(titled).toEqual([]);
  });
});
