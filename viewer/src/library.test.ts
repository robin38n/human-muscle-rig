import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";

// Which files of a library folder the viewer shows (tools/library.mjs, used by tools/viewer-assets.mjs).
const { bodyOf, isMotion } = await import(new URL("../../tools/library.mjs", import.meta.url).href);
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

  it("leaves out the baked file and other JSON", () => {
    expect(isMotion(file("baked.json", '{"poses": {"a": {"rotations": []}}}'))).toBe(false);
    expect(isMotion(file("other.json", '{"poses": {}, "jointNames": []}'))).toBe(false);
  });
});
