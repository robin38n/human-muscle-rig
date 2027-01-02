import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

const { bodyOf, forgetOthers, isMotion } = await import(new URL("../../tools/library.mjs", import.meta.url).href);
const dir = mkdtempSync(join(tmpdir(), "library-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));
const file = (name: string, text: string) => {
  writeFileSync(join(dir, name), text);
  return join(dir, name);
};

describe("a library's motion files", () => {
  it("takes a file in the public form, one with places of its own among them", () => {
    expect(isMotion(file("poses.json", '{"poses": {"a": {"angles": {}}}, "clips": {}, "setups": {}}'))).toBe(true);
    const own =
      '{"anchors": {"hip_top": {"joint": "pelvis", "at": [0.1, 0, 0]}}, "poses": {"a": {"hold": {"hip_top": "pin"}}}}';
    expect(isMotion(file("anchors.json", own))).toBe(true);
  });

  it("goes by the body a file is written on, the male one where it names none", () => {
    const hers = file("hers.json", '{"body": "female", "poses": {"a": {"angles": {}}}}');
    expect([isMotion(hers), bodyOf(hers)]).toEqual([true, "female"]);
    expect(bodyOf(file("his.json", '{"poses": {}}'))).toBe("male");
    expect(bodyOf(file("broken-too.json", "{"))).toBe("male");
  });

  it("takes a file that is no JSON, which the viewer says it cannot show", () => {
    expect(isMotion(file("broken.json", "{"))).toBe(true);
  });

  it("forgets the file and the frames of a move that is no longer among them, and nothing else", () => {
    const own = join(dir, "moves");
    for (const folder of ["stays", "gone", "female/stays", "mixed", "empty"])
      mkdirSync(join(own, folder), { recursive: true });
    const frames = ["stays/turn", "gone/turn", "gone/back", "female/stays/turn", "mixed/turn"];
    for (const clip of frames) writeFileSync(join(own, `${clip}.json.deflate`), "");
    for (const name of ["stays.json", "gone.json", "female/stays.json"])
      writeFileSync(join(own, name), '{"poses": {"a": {}}}');
    writeFileSync(join(own, "other.json"), '{"jointNames": []}');
    writeFileSync(join(own, "torn.json"), '{"poses": {');
    for (const folder of ["folder.json", "nested/turn.json.deflate"]) mkdirSync(join(own, folder), { recursive: true });
    writeFileSync(join(own, "mixed/note.md"), "");
    writeFileSync(join(own, "skeleton.sha256"), "");
    expect(forgetOthers(own, new Set(["stays"])).sort()).toEqual(["gone", "gone.json"]);
    expect(readdirSync(own).sort()).toEqual([
      "empty",
      "female",
      "folder.json",
      "mixed",
      "nested",
      "other.json",
      "skeleton.sha256",
      "stays",
      "stays.json",
      "torn.json",
    ]);
  });

  it("leaves out the baked file and other JSON", () => {
    expect(isMotion(file("baked.json", '{"poses": {"a": {"rotations": []}}}'))).toBe(false);
    expect(isMotion(file("other.json", '{"poses": {}, "jointNames": []}'))).toBe(false);
  });
});
