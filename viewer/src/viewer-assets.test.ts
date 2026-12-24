import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it, onTestFinished, vi } from "vitest";

// What the shot tool removes from the folder it renders into, and the library a viewer takes along
// (tools/viewer-assets.mjs, used by tools/viewer-shots.mjs and `pnpm viewer:build`).
const { bakedBeside, libraryFolders, pruneShots, servedFiles } = await import(
  new URL("../../tools/viewer-assets.mjs", import.meta.url).href
);
const dir = mkdtempSync(join(tmpdir(), "shots-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("what the viewer loads of a body", () => {
  const files = { glb: "a.glb", glbMeshopt: "a.meshopt.glb", notice: "a.md", motion: "a.motion.json" };
  const meta = {
    files,
    variants: { lite: { files: { glb: "a.lite.glb", glbMeshopt: "a.lite.meshopt.glb" } } },
    cover: { files: { glb: "a.cover.glb", glbMeshopt: "a.cover.meshopt.glb", usdz: "a.cover.usdz" } },
    face: { files: { glb: "a.face.glb", glbMeshopt: "a.face.meshopt.glb", usdz: "a.face.usdz" } },
    complete: { files: { glb: "a.complete.glb", usdz: "a.complete.usdz" } },
    setups: { wall: { files: { glb: "a.wall.glb", usdz: "a.wall.usdz" } } },
  };

  it("is every file its metadata names for the web, the face's and the skin's among them", () => {
    const online = [
      "a.meshopt.glb",
      "a.json",
      "a.md",
      "a.lite.meshopt.glb",
      "a.face.meshopt.glb",
      "a.cover.meshopt.glb",
      "a.motion.json",
      "a.wall.glb",
    ];
    expect(servedFiles(meta, "a", { publish: true })).toEqual(online);
    expect(servedFiles(meta, "a").sort()).toEqual([...online, "a.glb", "a.lite.glb"].sort());
  });

  it("asks for nothing a body does not have", () => {
    expect(servedFiles({ files, setups: {} }, "a", { publish: true })).toEqual([
      "a.meshopt.glb",
      "a.json",
      "a.md",
      "a.motion.json",
    ]);
  });
});

describe("the library of a viewer to put online", () => {
  afterAll(() => vi.unstubAllEnvs());

  it("is the repository's, and another only where VIEWER_LIBRARY names one", () => {
    vi.stubEnv("VIEWER_LIBRARY", undefined);
    const motion = fileURLToPath(new URL("../../motion", import.meta.url));
    expect(libraryFolders({ publish: true }).map((f: string) => resolve(f))).toEqual([motion, join(motion, "female")]);
    vi.stubEnv("VIEWER_LIBRARY", "/moves");
    expect(libraryFolders({ publish: true })).toEqual([resolve("/moves")]);
    vi.stubEnv("VIEWER_LIBRARY", "");
    expect(libraryFolders({ publish: true })).toEqual([]);
  });

  it("takes the baked frames beside a file that were baked on the skeleton shown", () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const folder = mkdtempSync(join(tmpdir(), "motion-"));
    onTestFinished(() => rmSync(folder, { recursive: true, force: true }));
    mkdirSync(join(folder, "bars"));
    for (const name of ["pull_up.json.deflate", "dip.json.deflate", "notes.txt"]) {
      writeFileSync(join(folder, "bars", name), "");
    }
    expect(bakedBeside(folder, "bars.json", "key")).toEqual([]); // baked on nobody knows what
    writeFileSync(join(folder, "skeleton.sha256"), "key\n");
    expect(bakedBeside(folder, "bars.json", "key")).toEqual(["dip", "pull_up"]);
    expect(bakedBeside(folder, "bars.json", "another")).toEqual([]);
    expect(bakedBeside(folder, "floor.json", "key")).toEqual([]);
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
