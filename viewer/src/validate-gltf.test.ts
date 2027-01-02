import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, expect, it } from "vitest";

const tool = fileURLToPath(new URL("../../tools/validate-gltf.mjs", import.meta.url));
const dir = mkdtempSync(join(tmpdir(), "validate-"));
afterAll(() => rmSync(dir, { recursive: true, force: true }));

const validated = (name: string, text: string) => {
  writeFileSync(join(dir, name), text);
  const { status, stdout, stderr } = spawnSync(process.execPath, [tool, join(dir, name)], { encoding: "utf8" });
  return { status, stdout: stdout.trim(), stderr };
};

it("passes a valid file with what it draws", () => {
  const { status, stdout } = validated("a.gltf", '{"asset": {"version": "2.0"}}');
  expect(status).toBe(0);
  expect(stdout).toMatch(/a\.gltf: 0 errors, 0 warnings, 0 infos, 0 hints \| 0 triangles, .*max influences 0$/);
});

it.each([
  ["a broken schema", "b.gltf", '{"asset": 3}', "TYPE_MISMATCH"],
  ["no JSON", "c.gltf", "{", "INVALID_JSON"],
  ["no glTF", "d.glb", "nothing of the kind", "no glTF that can be read"],
])("fails a file with %s and says what is wrong", (_, name, text, said) => {
  const { status, stdout, stderr } = validated(name, text);
  expect([status, stderr]).toEqual([1, ""]);
  expect(stdout).toContain(said);
});
