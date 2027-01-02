import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { BODIES, filesOf, plain } from "./body.mjs";

const library = createRequire(new URL("../viewer/package.json", import.meta.url));
const { unzipSync, zipSync } = library("three/addons/libs/fflate.module.js");

export const sumsOf = (id) => `${filesOf(id).name}.SHA256SUMS`;

function checked(folder, id) {
  const lines = readFileSync(join(folder, sumsOf(id)), "utf8")
    .trim()
    .split("\n");
  return lines.map((line) => {
    const [sum, file = ""] = line.split(/\s+/);
    const found = createHash("sha256")
      .update(readFileSync(join(folder, plain(file))))
      .digest("hex");
    if (found !== sum) throw new Error(`${file} is not the one the release lists`);
    return [file, sum];
  });
}

const listing = (files) => files.map(([file, sum]) => `${sum}  ${file}\n`).join("");

export function archivesOf(id, version, files) {
  const { name } = filesOf(id);
  const head = (file) => [".face.", ".complete."].some((part) => file.startsWith(name + part));
  const figure = (file) => /^(\.lite\..+|(\.meshopt)?\.glb|\.usdz)$/.test(file.slice(name.length));
  return {
    [`human-muscle-rig-${id}-${version}`]: files.filter((file) => !head(file)),
    [`human-muscle-rig-${id}-head-muscles-${version}`]: files.filter((file) => !figure(file)),
  };
}

export function singles(folder, id, out) {
  return ["glb", "usdz", "SHA256SUMS"].map((end) => {
    const file = `human-muscle-rig.${id}.${end}`;
    copyFileSync(join(folder, `${filesOf(id).name}.${end}`), join(out, file));
    return file;
  });
}

export function pack(folder, id, out) {
  const { version } = JSON.parse(readFileSync(join(folder, `${filesOf(id).name}.json`), "utf8"));
  const listed = checked(folder, id);
  const archives = archivesOf(
    id,
    version,
    listed.map(([file]) => file),
  );
  return Object.entries(archives).map(([archive, files]) => {
    const own = listed.filter(([file]) => files.includes(file));
    const content = Object.fromEntries(own.map(([file]) => [file, readFileSync(join(folder, file))]));
    content[sumsOf(id)] = Buffer.from(listing(own));
    writeFileSync(join(out, `${plain(archive)}.zip`), zipSync({ [archive]: content }));
    return `${archive}.zip`;
  });
}

export function extract(zip, folder) {
  mkdirSync(folder);
  for (const [path, bytes] of Object.entries(unzipSync(readFileSync(zip))))
    if (!path.endsWith("/")) writeFileSync(join(folder, plain(path.split("/").at(-1))), bytes);
  return folder;
}

function gathered(folders, id) {
  const all = new Map();
  for (const folder of folders) {
    for (const [file, sum] of checked(folder, id)) {
      if (all.has(file) && all.get(file)[1] !== sum) throw new Error(`${file} differs between two archives`);
      all.set(file, [file, sum, folder]);
    }
  }
  return [...all.keys()].sort().map((file) => all.get(file));
}

function versionOf(id, files) {
  const metadata = `${filesOf(id).name}.json`;
  const [, , folder] = files.find(([file]) => file === metadata) ?? [];
  if (!folder) throw new Error(`the release has no ${metadata}`);
  return JSON.parse(readFileSync(join(folder, metadata), "utf8")).version;
}

export function unpack(folders, root) {
  const found = BODIES.map((id) => ({ id, own: folders.filter((folder) => existsSync(join(folder, sumsOf(id)))) }));
  if (!found[0].own.length) throw new Error(`the release has no ${sumsOf(BODIES[0])}`);
  const whole = found
    .filter(({ own }) => own.length)
    .map(({ id, own }) => ({ id, files: gathered(own, id), release: filesOf(id).release }))
    .map((found) => ({ ...found, version: versionOf(found.id, found.files) }));
  for (const { release } of whole)
    if (existsSync(join(root, release))) throw new Error(`${release}/ is there already: move it away to fetch it anew`);
  for (const { id, files, release } of whole) {
    mkdirSync(join(root, release));
    for (const [file, , folder] of files) copyFileSync(join(folder, file), join(root, release, file));
    writeFileSync(join(root, release, sumsOf(id)), listing(files));
  }
  return whole.map(({ id, files, release, version }) => ({ id, release, version, count: files.length }));
}
