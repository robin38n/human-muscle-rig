// Sync the built models, the metadata and the notice of every built body into viewer/public/model/ (served and bundled
// by Vite), with a list of the bodies the viewer reads first, and the library into viewer/public/library/: every motion
// file (*.json) of the folders in VIEWER_LIBRARY (separated as PATH is; default build/library/ and that of each other
// body, build/<body>/library/, and none with --publish, for a viewer to put online), those written on another body than
// the male one in a folder of its name, each folder with an index the viewer reads when it starts. A folder that is missing adds nothing; so does a body other than the one
// asked for that is not wholly built.
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, delimiter, dirname, extname, join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { BODIES, body, filesOf } from "./body.mjs";
import { bodyOf, isMotion } from "./library.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");

function fileHash(path) {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

function sameFile(src, dst) {
  if (!existsSync(dst)) return false;
  const a = statSync(src);
  const b = statSync(dst);
  if (a.size !== b.size) return false;
  if (Math.abs(a.mtimeMs - b.mtimeMs) < 1) return true;
  return fileHash(src) === fileHash(dst);
}

export function syncFile(src, dst) {
  if (sameFile(src, dst)) return false;
  mkdirSync(dirname(dst), { recursive: true });
  cpSync(src, dst, { preserveTimestamps: true });
  return true;
}

function writeIfChanged(dst, text) {
  if (existsSync(dst) && readFileSync(dst, "utf8") === text) return false;
  mkdirSync(dirname(dst), { recursive: true });
  writeFileSync(dst, text);
  return true;
}

function walkFiles(dir, base = dir, out = []) {
  if (!existsSync(dir)) return out;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) walkFiles(full, base, out);
    else if (entry.isFile()) out.push(relative(base, full).replaceAll("\\", "/"));
  }
  return out;
}

function pruneDir(dir, keep) {
  if (!existsSync(dir)) return;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      pruneDir(full, keep);
      if (readdirSync(full).length === 0) rmSync(full, { recursive: true, force: true });
    } else if (!keep.has(full)) {
      rmSync(full, { force: true });
    }
  }
}

// The pictures of shots no longer in `names` that viewer-shots.mjs made in `dir`, known by the stamp it writes beside
// each, a sha256: files it did not make stay, whatever folder --out names.
export function pruneShots(dir, names) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const shot = entry.isFile() && entry.name.endsWith(".key") && entry.name.slice(0, -".key".length);
    if (!shot || names.has(shot)) continue;
    const stamp = join(dir, entry.name);
    if (statSync(stamp).size !== 64 || !/^[0-9a-f]{64}$/.test(readFileSync(stamp, "utf8"))) continue;
    rmSync(join(dir, `${shot}.png`), { force: true });
    rmSync(stamp);
  }
}

export function syncDir(srcDir, dstDir) {
  mkdirSync(dstDir, { recursive: true });
  const keep = new Set();
  let copied = 0;
  for (const rel of walkFiles(srcDir)) {
    const src = join(srcDir, rel);
    const dst = join(dstDir, rel);
    keep.add(dst);
    if (syncFile(src, dst)) copied++;
  }
  pruneDir(dstDir, keep);
  return copied;
}

// The folders whose motion files the viewer bundles: those VIEWER_LIBRARY names (separated as PATH is), else every
// body's build/<body>/library/, or none for a viewer to `publish`.
export function libraryFolders({ publish = false } = {}) {
  const builds = publish ? "" : BODIES.map((id) => join(root, filesOf(id).build, "library")).join(delimiter);
  return (process.env.VIEWER_LIBRARY ?? builds)
    .split(delimiter)
    .filter(Boolean)
    .map((f) => resolve(root, f));
}

export function syncAssets({ publish = false } = {}) {
  const target = join(root, "viewer", "public", "model");
  mkdirSync(target, { recursive: true });

  const shown = [];
  const keepModel = new Set();
  let total = 0;
  let copied = 0;
  for (const id of BODIES) {
    const { name, dist: built, release } = filesOf(id);
    const dist = publish ? release : built;
    const missing = (f) => {
      console.error(`missing ${dist}/${f}: ${publish ? "the last release goes there" : `build the ${id} model first`}`);
      process.exit(1);
    };
    if (!existsSync(join(root, dist, `${name}.json`))) {
      if (id === body) missing(`${name}.json`); // the body asked for; another one is shown where it is built
      continue;
    }
    const meta = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
    const files = [meta.files.glbMeshopt, `${name}.json`, meta.files.notice];
    // the lighter model, when the metadata has one (its USDZ is not for the web)
    const lite = meta.variants?.lite?.files;
    if (lite) files.push(lite.glbMeshopt);
    // the viewer loads the compressed models; only the tools ask for the others (?glb=)
    if (!publish) files.push(meta.files.glb, ...(lite ? [lite.glb] : []));
    // the examples as a motion file: what a file opened in the viewer builds on, and the legs of the examples that reach
    if (meta.files.motion) files.push(meta.files.motion);
    // the equipment: one GLB per setup, at the names the metadata gives
    files.push(...Object.values(meta.setups).map(({ files: setup }) => setup.glb));
    const absent = files.find((f) => !existsSync(join(root, dist, f)));
    if (absent && id === body) missing(absent);
    if (absent) {
      console.warn(`left out the ${id} model: ${dist}/${absent} is missing`);
      continue;
    }
    for (const f of files) {
      const dst = join(target, f);
      keepModel.add(dst);
      if (syncFile(join(root, dist, f), dst)) copied++;
    }
    shown.push({ id, metadata: `${name}.json` });
    total += files.length;
  }
  const bodiesPath = join(target, "bodies.json");
  keepModel.add(bodiesPath);
  writeIfChanged(bodiesPath, JSON.stringify({ bodies: shown }) + "\n");
  pruneDir(target, keepModel);
  console.log(
    `synced ${total} files to viewer/public/model/ (${copied} copied, ${total - copied} unchanged; ${shown.map(({ id }) => id).join(", ")})`,
  );

  const shelf = join(root, "viewer", "public", "library");
  const shelved = new Map(BODIES.map((id) => [id, []]));
  const shelfOf = (id) => (id === BODIES[0] ? shelf : join(shelf, id));
  const keepShelf = new Set();
  for (const id of BODIES) mkdirSync(shelfOf(id), { recursive: true });
  for (const folder of libraryFolders({ publish })) {
    if (!existsSync(folder)) continue;
    const files = readdirSync(folder).filter((f) => extname(f) === ".json" && isMotion(join(folder, f)));
    for (const file of files.sort()) {
      const id = bodyOf(join(folder, file));
      const taken = shelved.get(id);
      if (!taken) continue; // a body this viewer has no model of
      // a name another folder took gets a number
      let name = file;
      for (let k = 2; taken.includes(name); k++) name = `${basename(file, ".json")}-${k}.json`;
      const dst = join(shelfOf(id), name);
      keepShelf.add(dst);
      syncFile(join(folder, file), dst);
      taken.push(name);
    }
  }
  for (const [id, files] of shelved) {
    const idx = join(shelfOf(id), "index.json");
    keepShelf.add(idx);
    writeIfChanged(idx, JSON.stringify({ files }) + "\n");
  }
  pruneDir(shelf, keepShelf);
  const count = [...shelved.values()].flat().length;
  if (count) console.log(`synced ${count} motion file${count > 1 ? "s" : ""} to viewer/public/library/`);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  syncAssets({ publish: process.argv.includes("--publish") });
}
