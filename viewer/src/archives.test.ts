import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { unzipSync, zipSync } from "three/addons/libs/fflate.module.js";
import { expect, it, onTestFinished } from "vitest";

const { extract, pack, singles, unpack } = await import(new URL("../../tools/archives.mjs", import.meta.url).href);

const HIS = "human-muscle-rig";
const HER = "human-muscle-rig.female";
const SHARED = ["NOTICE.md", "clip.squat.json.deflate", "json", "motion.json"];
const FIGURE = ["glb", "lite.glb", "lite.noclips.usdz", "meshopt.glb", "usdz"];
const HEAD = ["complete.glb", "complete.meshopt.glb", "complete.usdz", "face.glb", "face.meshopt.glb", "face.usdz"];
const named = (...ends: string[]) => ends.map((end) => `${HER}.${end}`).sort();
const sumOf = (data: string | Uint8Array) => createHash("sha256").update(data).digest("hex");

function scratch() {
  const dir = mkdtempSync(join(tmpdir(), "archives-"));
  onTestFinished(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function build(folder: string, name: string, ends = [...SHARED, ...FIGURE, ...HEAD], version = "9.9.9") {
  mkdirSync(folder);
  const lines = ends.map((end) => {
    const text = end === "json" ? JSON.stringify({ version }) : `${name} ${end}`;
    writeFileSync(join(folder, `${name}.${end}`), text);
    return `${sumOf(text)}  ${name}.${end}\n`;
  });
  writeFileSync(
    join(folder, `${name}.SHA256SUMS`),
    lines.sort((a, b) => (a.slice(66) < b.slice(66) ? -1 : 1)).join(""),
  );
  return folder;
}

function release() {
  const dir = scratch();
  const built = [build(join(dir, "built-male"), HIS), build(join(dir, "built-female"), HER)];
  const names = built.map((folder, i) => pack(folder, ["male", "female"][i], dir) as string[]);
  const folders = names.flat().map((zip) => extract(join(dir, zip), join(dir, zip.slice(0, -4))));
  const root = join(dir, "root");
  mkdirSync(root);
  return { dir, built, names, folders, root };
}

it("a body has an archive with the figure and one with the muscles of the head, each with what both need", () => {
  const { dir, names, folders } = release();
  expect(names[1]).toEqual(["human-muscle-rig-female-9.9.9.zip", "human-muscle-rig-female-head-muscles-9.9.9.zip"]);
  expect(readdirSync(folders[2]).sort()).toEqual(named("SHA256SUMS", ...SHARED, ...FIGURE));
  expect(readdirSync(folders[3]).sort()).toEqual(named("SHA256SUMS", ...SHARED, ...HEAD));
  for (const zip of names[1])
    for (const path of Object.keys(unzipSync(readFileSync(join(dir, zip)))))
      expect(path.startsWith(`${zip.slice(0, -4)}/`) && path.split("/").length).toBe(2);
});

it("a file attached by itself names its body, the male one too", () => {
  const dir = scratch();
  for (const [id, name] of [
    ["male", HIS],
    ["female", HER],
  ]) {
    const ends = ["glb", "usdz", "SHA256SUMS"];
    const [built, out] = [build(join(dir, id), name, ["glb", "usdz"]), join(dir, `${id}-out`)];
    mkdirSync(out);
    const files = ends.map((end) => `human-muscle-rig.${id}.${end}`);
    expect(singles(built, id, out)).toEqual(files);
    expect(files.map((file) => readFileSync(join(out, file)))).toEqual(
      ends.map((end) => readFileSync(join(built, `${name}.${end}`))),
    );
  }
});

it("all together are the release as it was built, to the byte", () => {
  const { built, folders, root } = release();
  expect(unpack(folders, root)).toEqual([
    { id: "male", release: "dist", version: "9.9.9", count: 15 },
    { id: "female", release: "dist-female", version: "9.9.9", count: 15 },
  ]);
  for (const [i, folder] of ["dist", "dist-female"].entries()) {
    expect(readdirSync(join(root, folder)).sort()).toEqual(readdirSync(built[i]).sort());
    for (const file of readdirSync(built[i]))
      expect(readFileSync(join(root, folder, file))).toEqual(readFileSync(join(built[i], file)));
  }
});

it("a file that is not the one listed is refused, and nothing of the release is laid down", () => {
  const { folders, root } = release();
  writeFileSync(join(folders[2], `${HER}.glb`), "another");
  expect(() => unpack(folders, root)).toThrow(`${HER}.glb is not the one the release lists`);
  expect(readdirSync(root)).toEqual([]);
});

it("where the metadata of one body cannot be read, the other body is not laid down either", () => {
  const { folders, root } = release();
  for (const folder of folders.slice(2)) {
    const [metadata, list] = ["json", "SHA256SUMS"].map((end) => join(folder, `${HER}.${end}`));
    const sums = readFileSync(list, "utf8").replace(sumOf(readFileSync(metadata)), sumOf('{"version": '));
    writeFileSync(metadata, '{"version": ');
    writeFileSync(list, sums);
  }
  expect(() => unpack(folders, root)).toThrow(SyntaxError);
  expect(readdirSync(root)).toEqual([]);
});

it("an archive is written into the folder asked for, whatever version the metadata names", () => {
  const dir = scratch();
  const out = join(dir, "out");
  mkdirSync(out);
  const built = build(join(dir, "built"), HIS, ["json"], "x/../../outside");
  expect(() => pack(built, "male", out)).toThrow("is no name of a file");
  expect(readdirSync(dir).sort()).toEqual(["built", "out"]);
});

it("where one body's folder is there already, the other body is not laid down either", () => {
  const { folders, root } = release();
  mkdirSync(join(root, "dist-female"));
  expect(() => unpack(folders, root)).toThrow("dist-female/ is there already");
  expect(existsSync(join(root, "dist"))).toBe(false);
});

it.each(["../secret.txt", "..", "sub/secret.txt", "sub\\secret.txt", ""])("a list that names %j is refused", (file) => {
  const { dir, folders, root } = release();
  writeFileSync(join(dir, "secret.txt"), "secret");
  writeFileSync(join(folders[0], `${HIS}.SHA256SUMS`), `${sumOf("secret")}  ${file}\n`);
  expect(() => unpack(folders, root)).toThrow("is no name of a file");
  expect(readdirSync(root)).toEqual([]);
});

it("an archive lays its files into the folder asked for, whatever path they have in it", () => {
  const dir = scratch();
  const bytes = new TextEncoder().encode("inside");
  writeFileSync(join(dir, "a.zip"), zipSync({ "x/../../a.txt": bytes, "y/b.txt": bytes }));
  expect(readdirSync(extract(join(dir, "a.zip"), join(dir, "a"))).sort()).toEqual(["a.txt", "b.txt"]);
  writeFileSync(join(dir, "b.zip"), zipSync({ "x/..": bytes }));
  expect(() => extract(join(dir, "b.zip"), join(dir, "b"))).toThrow("is no name of a file");
});

it("an archive packed again has nothing left of the one before it", () => {
  const dir = scratch();
  const first = pack(build(join(dir, "first"), HER), "female", dir);
  expect(pack(build(join(dir, "second"), HER, ["glb", "json"]), "female", dir)).toEqual(first);
  const packed = Object.keys(unzipSync(readFileSync(join(dir, first[0])))).filter((path) => !path.endsWith("/"));
  expect(packed.map((path) => path.split("/")[1]).sort()).toEqual(named("SHA256SUMS", "glb", "json"));
});
