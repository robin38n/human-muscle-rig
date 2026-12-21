import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterAll, describe, expect, it, vi } from "vitest";

// What the shot tool removes from the folder it renders into, and the library a viewer takes along
// (tools/viewer-assets.mjs, used by tools/viewer-shots.mjs and `pnpm viewer:build`; tools/viewer-publish.mjs).
const { libraryFolders, pruneShots } = await import(new URL("../../tools/viewer-assets.mjs", import.meta.url).href);
const { libraryIn } = await import(new URL("../../tools/viewer-publish.mjs", import.meta.url).href);
const dir = mkdtempSync(join(tmpdir(), "shots-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("the library of a viewer to put online", () => {
  afterAll(() => vi.unstubAllEnvs());

  it("is none but one that VIEWER_LIBRARY names", () => {
    vi.stubEnv("VIEWER_LIBRARY", undefined);
    expect(libraryFolders()).toHaveLength(2); // each body's
    expect(libraryFolders({ publish: true })).toEqual([]);
    vi.stubEnv("VIEWER_LIBRARY", "/moves");
    expect(libraryFolders({ publish: true })).toEqual([resolve("/moves")]);
  });

  it("is found in a built viewer, in the folder of either body, and an empty one is none", () => {
    const site = mkdtempSync(join(tmpdir(), "site-"));
    afterAll(() => rmSync(site, { recursive: true, force: true }));
    expect(libraryIn(site)).toEqual([]);
    mkdirSync(join(site, "library", "female"), { recursive: true });
    for (const folder of ["library", "library/female"]) writeFileSync(join(site, folder, "index.json"), "{}");
    expect(libraryIn(site)).toEqual([]);
    writeFileSync(join(site, "library", "female", "moves.json"), "{}");
    expect(libraryIn(site)).toEqual([join("female", "moves.json")]);
  });
});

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
