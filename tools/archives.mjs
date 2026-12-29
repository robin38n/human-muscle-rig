import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { filesOf } from "./body.mjs";

export const sumsOf = (id) => `${filesOf(id).name}.SHA256SUMS`;

function checked(folder, id) {
  const lines = readFileSync(join(folder, sumsOf(id)), "utf8")
    .trim()
    .split("\n");
  return lines.map((line) => {
    const [sum, file] = line.split(/\s+/);
    const found = createHash("sha256")
      .update(readFileSync(join(folder, file)))
      .digest("hex");
    if (found !== sum) throw new Error(`${file} is not the one the release lists`);
    return [file, sum];
  });
}

function put(listed, id, target) {
  mkdirSync(target);
  for (const [file, , folder] of listed) copyFileSync(join(folder, file), join(target, file));
  writeFileSync(join(target, sumsOf(id)), listed.map(([file, sum]) => `${sum}  ${file}\n`).join(""));
}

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
    const own = listed.filter(([file]) => files.includes(file)).map((entry) => [...entry, folder]);
    put(own, id, join(out, archive));
    execFileSync("zip", ["-q", "-r", `${archive}.zip`, archive], { cwd: out });
    rmSync(join(out, archive), { recursive: true });
    return `${archive}.zip`;
  });
}

export function unpack(folders, id, target) {
  const all = new Map();
  for (const folder of folders) {
    for (const [file, sum] of checked(folder, id)) {
      if (all.has(file) && all.get(file)[1] !== sum) throw new Error(`${file} differs between two archives`);
      all.set(file, [file, sum, folder]);
    }
  }
  put(
    [...all.keys()].sort().map((file) => all.get(file)),
    id,
    target,
  );
  return all.size;
}
