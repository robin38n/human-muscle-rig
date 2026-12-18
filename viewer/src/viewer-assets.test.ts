import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

// What the shot tool removes from the folder it renders into (tools/viewer-assets.mjs, used by tools/viewer-shots.mjs).
const { pruneShots } = await import(new URL("../../tools/viewer-assets.mjs", import.meta.url).href);
const dir = mkdtempSync(join(tmpdir(), "shots-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("the folder of the shots", () => {
  it("loses only the pictures of shots no longer listed that the tool stamped", () => {
    const stamp = "0123456789abcdef".repeat(4);
    const files = {
      "kept.png": "png", // a shot still listed
      "kept.key": stamp,
      "gone.png": "png", // a shot no longer listed
      "gone.key": stamp,
      "photo.png": "png", // no stamp beside it: not the tool's
      "talk.png": "png", // beside a .key that is no stamp
      "talk.key": "a file of another kind",
    };
    for (const [name, text] of Object.entries(files)) writeFileSync(join(dir, name), text);
    mkdirSync(join(dir, "slides.key")); // a folder, as a presentation can be
    pruneShots(dir, new Set(["kept"]));
    expect(readdirSync(dir).sort()).toEqual([
      "kept.key",
      "kept.png",
      "photo.png",
      "slides.key",
      "talk.key",
      "talk.png",
    ]);
  });
});
