// Copy the built models, the metadata and the notice into viewer/public/model/ (served and bundled by Vite), and the
// library into viewer/public/library/: every motion file (*.json) of the folders in VIEWER_LIBRARY (separated as PATH
// is; default build/library/), with an index the viewer reads when it starts. A folder that is missing adds nothing.
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, delimiter, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const meta = JSON.parse(readFileSync(join(root, "dist", "human-muscle-rig.json"), "utf8"));
const files = ["human-muscle-rig.glb", "human-muscle-rig.meshopt.glb", "human-muscle-rig.json", meta.files.notice];
// the lighter model, when the metadata has one (its USDZ is not for the web)
const lite = meta.variants?.lite?.files;
if (lite) files.push(lite.glb, lite.glbMeshopt);
// the examples as a motion file: what a file opened in the viewer builds on, and the legs of the examples that reach
if (meta.files.motion) files.push(meta.files.motion);

const target = join(root, "viewer", "public", "model");
mkdirSync(target, { recursive: true });
for (const f of files) {
  const from = join(root, "dist", f);
  if (!existsSync(from)) {
    console.error(`missing dist/${f}: build the model first`);
    process.exit(1);
  }
  cpSync(from, join(target, f));
}
// the equipment: one GLB per setup, at the names the metadata gives
for (const { files: setup } of Object.values(meta.setups)) {
  mkdirSync(dirname(join(target, setup.glb)), { recursive: true });
  cpSync(join(root, "dist", setup.glb), join(target, setup.glb));
}
console.log(`copied ${files.length + Object.keys(meta.setups).length} files to viewer/public/model/`);

const shelf = join(root, "viewer", "public", "library");
rmSync(shelf, { recursive: true, force: true }); // none left from a library before
mkdirSync(shelf, { recursive: true });
const folders = (process.env.VIEWER_LIBRARY ?? join(root, "build", "library")).split(delimiter).filter(Boolean);
// a motion file in the public form, not the baked one `pipeline motion --out` writes beside it; one that is no JSON
// is taken, and the viewer says why it cannot show it
const MOTION = new Set(["$schema", "poses", "clips", "setups"]);
function isMotion(path) {
  let data;
  try {
    data = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return true;
  }
  const poses = Object.values(data?.poses ?? {});
  return !!data && Object.keys(data).every((key) => MOTION.has(key)) && !poses.some((p) => p?.rotations);
}
const shelved = [];
for (const folder of folders.map((f) => resolve(root, f))) {
  if (!existsSync(folder)) continue;
  const files = readdirSync(folder).filter((f) => extname(f) === ".json" && isMotion(join(folder, f)));
  for (const file of files.sort()) {
    // a name another folder took gets a number
    let name = file;
    for (let k = 2; shelved.includes(name); k++) name = `${basename(file, ".json")}-${k}.json`;
    cpSync(join(folder, file), join(shelf, name));
    shelved.push(name);
  }
}
writeFileSync(join(shelf, "index.json"), JSON.stringify({ files: shelved }) + "\n");
if (shelved.length)
  console.log(`copied ${shelved.length} motion file${shelved.length > 1 ? "s" : ""} to viewer/public/library/`);
