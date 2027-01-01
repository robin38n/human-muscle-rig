import { createHash } from "node:crypto";
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { unzipSync } from "three/addons/libs/fflate.module.js";
import { expect, it, onTestFinished } from "vitest";

const { pack, singles, unpack } = await import(new URL("../../tools/archives.mjs", import.meta.url).href);

const HER = "human-muscle-rig.female";
const SHARED = ["NOTICE.md", "clip.squat.json.deflate", "json", "motion.json"];
const FIGURE = ["glb", "lite.glb", "lite.noclips.usdz", "meshopt.glb", "usdz"];
const HEAD = ["complete.glb", "complete.meshopt.glb", "complete.usdz", "face.glb", "face.meshopt.glb", "face.usdz"];
const named = (...ends: string[]) => ends.map((end) => `${HER}.${end}`).sort();

function release() {
  const dir = mkdtempSync(join(tmpdir(), "archives-"));
  onTestFinished(() => rmSync(dir, { recursive: true, force: true }));
  const built = join(dir, "built");
  mkdirSync(built);
  const lines = named(...SHARED, ...FIGURE, ...HEAD).map((file) => {
    const text = file.endsWith("female.json") ? '{"version": "9.9.9"}' : file;
    writeFileSync(join(built, file), text);
    return `${createHash("sha256").update(text).digest("hex")}  ${file}\n`;
  });
  writeFileSync(join(built, `${HER}.SHA256SUMS`), lines.join(""));
  const names = pack(built, "female", dir);
  const folders = names.map((zip: string) => {
    const name = zip.slice(0, -4);
    const folder = join(dir, name);
    mkdirSync(folder);
    for (const [path, bytes] of Object.entries(unzipSync(readFileSync(join(dir, zip))))) {
      if (path === `${name}/`) continue;
      const parts = path.split("/");
      expect(parts).toEqual([name, expect.stringMatching(/^[\w.-]+$/)]);
      writeFileSync(join(folder, parts[1]), bytes);
    }
    return folder;
  });
  return { dir, built, names, folders };
}

it("a body has an archive with the figure and one with the muscles of the head, each with what both need", () => {
  const { names, folders } = release();
  expect(names).toEqual(["human-muscle-rig-female-9.9.9.zip", "human-muscle-rig-female-head-muscles-9.9.9.zip"]);
  expect(readdirSync(folders[0]).sort()).toEqual(named("SHA256SUMS", ...SHARED, ...FIGURE));
  expect(readdirSync(folders[1]).sort()).toEqual(named("SHA256SUMS", ...SHARED, ...HEAD));
});

it("a file attached by itself names its body, the male one too", () => {
  const dir = mkdtempSync(join(tmpdir(), "singles-"));
  onTestFinished(() => rmSync(dir, { recursive: true, force: true }));
  for (const [id, name] of [
    ["male", "human-muscle-rig"],
    ["female", HER],
  ]) {
    const [built, out] = [join(dir, id), join(dir, `${id}-out`)];
    [built, out].forEach((folder) => mkdirSync(folder));
    const ends = ["glb", "usdz", "SHA256SUMS"];
    for (const end of ends) writeFileSync(join(built, `${name}.${end}`), `${id} ${end}`);
    const files = ends.map((end) => `human-muscle-rig.${id}.${end}`);
    expect(singles(built, id, out)).toEqual(files);
    expect(files.map((file) => readFileSync(join(out, file), "utf8"))).toEqual(ends.map((end) => `${id} ${end}`));
  }
});

it("both together are the release as it was built, to the byte", () => {
  const { dir, built, folders } = release();
  const target = join(dir, "again");
  unpack(folders, "female", target);
  expect(readdirSync(target).sort()).toEqual(readdirSync(built).sort());
  for (const file of readdirSync(built))
    expect(readFileSync(join(target, file))).toEqual(readFileSync(join(built, file)));
});

it("a file that is not the one listed is refused", () => {
  const { dir, folders } = release();
  writeFileSync(join(folders[0], `${HER}.glb`), "another");
  expect(() => unpack(folders, "female", join(dir, "again"))).toThrow(`${HER}.glb is not the one the release lists`);
});
