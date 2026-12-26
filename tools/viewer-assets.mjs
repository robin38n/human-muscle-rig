// Sync the built models, the metadata and the notice of every built body into viewer/public/model/ (served and bundled
// by Vite), with a list of the bodies the viewer reads first, and the library into viewer/public/library/: every motion
// file (*.json) of the folders `libraryFolders` gives, those written on another body than the male one in a folder of its
// name, each with the baked frames of its clips that lie beside it (`bakedBeside`), and each folder with an index the
// viewer reads when it starts. A folder that is missing adds nothing; so does a body other than the one asked for that
// is not wholly built.
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { basename, delimiter, dirname, extname, join, relative, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { BODIES, body, filesOf, motionOf, root } from "./body.mjs";
import { BAKED, SKELETON, bodyOf, isMotion } from "./library.mjs";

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
  for (const rel of walkFiles(srcDir)) {
    const src = join(srcDir, rel);
    const dst = join(dstDir, rel);
    keep.add(dst);
    syncFile(src, dst);
  }
  pruneDir(dstDir, keep);
}

// The folders whose motion files the viewer bundles: those VIEWER_LIBRARY names (separated as PATH is), else a library
// of one's own in every body's build/<body>/library/, else the repository's. A viewer to `publish` takes the repository's
// anyhow, for each body it shows those made for its skeleton (`skeletons`, by body).
export function libraryFolders({ publish = false, skeletons } = {}) {
  const named = process.env.VIEWER_LIBRARY?.split(delimiter).filter(Boolean);
  if (named) return named.map((f) => resolve(root, f));
  const own = BODIES.map((id) => join(root, filesOf(id).build, "library"));
  if (!publish) return own.some((f) => existsSync(f)) ? own : BODIES.map((id) => motionOf(id));
  return [...skeletons].map(([id, skeleton]) => {
    const folder = bakedOn(skeleton, [motionOf(id), motionOf(id, true)]);
    if (!folder) throw new Error(`motion/ has no moves for the skeleton of the released ${id} model`);
    return folder;
  });
}

const keyOf = (folder) => {
  const key = join(folder, SKELETON);
  return existsSync(key) ? readFileSync(key, "utf8").trim() : null;
};

// The first of these folders whose frames were baked on this skeleton.
export const bakedOn = (skeleton, folders) => folders.find((folder) => keyOf(folder) === skeleton);

// Whether the viewer lists what these folders hold among the examples, in one list: the repository's own files. Those of
// a library keep a row each.
export const flatOf = (folders) =>
  folders.every((folder) => BODIES.some((id) => [motionOf(id), motionOf(id, true)].includes(folder)));

// The clips of a motion file whose frames lie baked beside it (tools/bake-motion.mjs), by name: none where they were
// baked on another skeleton than the model shown, for the viewer then places them itself.
export function bakedBeside(folder, file, skeleton) {
  const [frames, key] = [join(folder, basename(file, ".json")), keyOf(folder)];
  if (!existsSync(frames) || !key) return [];
  if (key !== skeleton) {
    console.warn(`${relative(root, frames)}: baked on another skeleton, left out`);
    return [];
  }
  return readdirSync(frames)
    .filter((f) => f.endsWith(BAKED))
    .map((f) => f.slice(0, -BAKED.length))
    .sort();
}

// What the viewer loads of a body, by its metadata: the compressed models, the metadata itself, the notice, the examples
// and the equipment, and, but for a viewer to `publish`, the models as they are, which only the tools ask for (?glb=).
export function servedFiles(meta, name, { publish = false } = {}) {
  const files = [meta.files.glbMeshopt, `${name}.json`, meta.files.notice];
  // the lighter model, when the metadata has one (its USDZ is not for the web)
  const lite = meta.variants?.lite?.files;
  if (lite) files.push(lite.glbMeshopt);
  if (meta.files.coverMeshopt) files.push(meta.files.coverMeshopt); // skin and fat, where the model has them apart
  if (meta.plainHead) files.push(meta.plainHead.files.glb); // the head without a face
  if (!publish) files.push(meta.files.glb, ...(lite ? [lite.glb] : []));
  // the examples as a motion file: what a file opened in the viewer builds on, and the legs of the examples that reach
  if (meta.files.motion) files.push(meta.files.motion);
  // the equipment: one GLB per setup, at the names the metadata gives
  files.push(...Object.values(meta.setups).map(({ files: setup }) => setup.glb));
  return files;
}

export function syncAssets({ publish = false } = {}) {
  const target = join(root, "viewer", "public", "model");
  mkdirSync(target, { recursive: true });

  const shown = [];
  const skeletons = new Map();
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
    const files = servedFiles(meta, name, { publish });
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
    skeletons.set(id, meta.compatibility?.skeletonSha256);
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
  const baked = new Map(BODIES.map((id) => [id, {}]));
  const shelfOf = (id) => (id === BODIES[0] ? shelf : join(shelf, id));
  const keepShelf = new Set();
  for (const id of BODIES) mkdirSync(shelfOf(id), { recursive: true });
  const folders = libraryFolders({ publish, skeletons });
  for (const folder of folders) {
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
      const clips = bakedBeside(folder, file, skeletons.get(id));
      for (const clip of clips) {
        const frames = join(shelfOf(id), basename(name, ".json"), clip + BAKED);
        keepShelf.add(frames);
        syncFile(join(folder, basename(file, ".json"), clip + BAKED), frames);
      }
      if (clips.length) baked.get(id)[name] = clips;
    }
  }
  for (const [id, files] of shelved) {
    const idx = join(shelfOf(id), "index.json");
    keepShelf.add(idx);
    writeIfChanged(idx, JSON.stringify({ files, baked: baked.get(id), flat: flatOf(folders) }) + "\n");
  }
  pruneDir(shelf, keepShelf);
  const count = [...shelved.values()].flat().length;
  if (count) console.log(`synced ${count} motion file${count > 1 ? "s" : ""} to viewer/public/library/`);
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  syncAssets({ publish: process.argv.includes("--publish") });
}
