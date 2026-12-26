import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it, onTestFinished, vi } from "vitest";

// What the shot tool removes from the folder it renders into, and the library a viewer takes along
// (tools/viewer-assets.mjs, used by tools/viewer-shots.mjs and `pnpm viewer:build`).
const { bakedBeside, bakedOn, flatOf, libraryFolders, pruneShots, servedFiles } = await import(
  new URL("../../tools/viewer-assets.mjs", import.meta.url).href
);
const { BODIES, filesOf, motionOf } = await import(new URL("../../tools/body.mjs", import.meta.url).href);
const dir = mkdtempSync(join(tmpdir(), "shots-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

describe("what the viewer loads of a body", () => {
  const files = { glb: "a.glb", glbMeshopt: "a.meshopt.glb", notice: "a.md", motion: "a.motion.json" };
  const meta = {
    files,
    variants: { lite: { files: { glb: "a.lite.glb", glbMeshopt: "a.lite.meshopt.glb" } } },
    plainHead: { files: { glb: "a.head.glb", usdz: "a.head.usdz" } },
    setups: { wall: { files: { glb: "a.wall.glb", usdz: "a.wall.usdz" } } },
  };

  it("is every file its metadata names for the web, the plain head's among them", () => {
    const online = [
      "a.meshopt.glb",
      "a.json",
      "a.md",
      "a.lite.meshopt.glb",
      "a.head.glb",
      "a.motion.json",
      "a.wall.glb",
    ];
    expect(servedFiles(meta, "a", { publish: true })).toEqual(online);
    expect(servedFiles(meta, "a").sort()).toEqual([...online, "a.glb", "a.lite.glb"].sort());
  });

  it("has skin and fat in a file of their own where the metadata names one", () => {
    const parted = { ...meta, files: { ...files, coverMeshopt: "a.cover.meshopt.glb" } };
    expect(servedFiles(parted, "a", { publish: true })).toContain("a.cover.meshopt.glb");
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

describe("what the page asks for before its script", () => {
  const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  const script = [...html.matchAll(/<script>([^]*?)<\/script>/g)].map(([, code]) => code).join("\n");
  // the page's own scripts run as at a visit, with what the last one stored and the page's query
  const asked = (stored: Record<string, string> = {}, search = "") => {
    const window: { ahead?: Record<string, Promise<string>> } = {};
    const document = { documentElement: { dataset: {}, classList: { add() {} } } };
    const localStorage = { getItem: (key: string) => stored[key] ?? null };
    const fetch = async (url: string) => url;
    const [matchMedia, setTimeout] = [() => ({}), () => 0];
    const page = { window, document, localStorage, fetch, location: { search }, matchMedia, setTimeout };
    new Function(...Object.keys(page), script)(...Object.values(page));
    return Object.keys(window.ahead!).map((url) => url.replace("./model/", ""));
  };

  it("is the list of the bodies, the metadata and the model of the one it starts on", () => {
    const [his, hers] = ["human-muscle-rig", "human-muscle-rig.female"];
    expect(asked()).toEqual(["bodies.json", `${his}.json`, `${his}.meshopt.glb`]);
    expect(asked({ "hmr.body": "female" })).toEqual(["bodies.json", `${hers}.json`, `${hers}.meshopt.glb`]);
    expect(asked({ "hmr.body": "female" }, "?body=male")).toEqual(asked());
    expect(asked({}, "?body=female&glb=human-muscle-rig.female.glb")).toEqual(["bodies.json", `${hers}.json`]);
    expect(asked({ "hmr.head": "plain" })).toEqual([...asked(), `${his}.head.glb`]);
  });

  const built = (id: string) => new URL(`../../${filesOf(id).dist}/${filesOf(id).name}.json`, import.meta.url);
  it.each((BODIES as string[]).filter((id) => existsSync(built(id))))(
    "is served under those names for the %s body",
    (id) => {
      const meta = JSON.parse(readFileSync(built(id), "utf8"));
      const names = [`${filesOf(id).name}.json`, meta.files.glbMeshopt];
      if (meta.plainHead) names.push(meta.plainHead.files.glb); // not of a model built with `--no-cover`
      expect(asked({ "hmr.body": id, "hmr.head": "plain" }).slice(1)).toEqual(expect.arrayContaining(names));
      expect(servedFiles(meta, filesOf(id).name, { publish: true })).toEqual(expect.arrayContaining(names));
    },
  );
});

describe("the library of a viewer to put online", () => {
  afterAll(() => vi.unstubAllEnvs());

  const keys = BODIES.map((id: string) => [id, readFileSync(join(motionOf(id), "skeleton.sha256"), "utf8").trim()]);
  const online = { publish: true, skeletons: new Map(keys) };

  it("is the repository's, and another only where VIEWER_LIBRARY names one", () => {
    vi.stubEnv("VIEWER_LIBRARY", undefined);
    const motion = fileURLToPath(new URL("../../motion", import.meta.url));
    expect(libraryFolders(online).map((f: string) => resolve(f))).toEqual([motion, join(motion, "female")]);
    vi.stubEnv("VIEWER_LIBRARY", "/moves");
    expect(libraryFolders(online)).toEqual([resolve("/moves")]);
    vi.stubEnv("VIEWER_LIBRARY", "");
    expect(libraryFolders(online)).toEqual([]);
  });

  it("is made for the skeletons of the bodies shown, or there is no viewer", () => {
    vi.stubEnv("VIEWER_LIBRARY", undefined);
    expect(libraryFolders({ publish: true, skeletons: new Map(keys.slice(0, 1)) })).toEqual([motionOf("male")]);
    const another = new Map([["male", "a skeleton that nothing was baked on"]]);
    expect(() => libraryFolders({ publish: true, skeletons: another })).toThrow("no moves for the skeleton");

    const [built, released, bare] = ["built", "released", "bare"].map((name) => mkdtempSync(join(tmpdir(), name)));
    onTestFinished(() => [built, released, bare].forEach((f) => rmSync(f, { recursive: true, force: true })));
    writeFileSync(join(built, "skeleton.sha256"), "new\n");
    writeFileSync(join(released, "skeleton.sha256"), "old\n");
    expect(["new", "old", undefined].map((key) => bakedOn(key, [built, released]))).toEqual([
      built,
      released,
      undefined,
    ]);
    expect(bakedOn("old", [bare])).toBeUndefined();
  });

  it("is one list with the examples where it is the repository's, and a row for each file where it is another", () => {
    vi.stubEnv("VIEWER_LIBRARY", undefined);
    expect(flatOf(libraryFolders(online))).toBe(true);
    expect(flatOf(BODIES.map((id: string) => motionOf(id, true)))).toBe(true);
    vi.stubEnv("VIEWER_LIBRARY", "/moves");
    expect(flatOf(libraryFolders())).toBe(false);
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
