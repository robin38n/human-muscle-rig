// Copy the built models, the metadata and the notice of every built body into viewer/public/model/ (served and bundled
// by Vite), with a list of the bodies the viewer reads first, and the library into viewer/public/library/: every motion
// file (*.json) of the folders in VIEWER_LIBRARY (separated as PATH is; default build/library/ and that of each other
// body, build/<body>/library/), those written on another body than the male one in a folder of its name, each folder with
// an index the viewer reads when it starts. A folder that is missing adds nothing; so does a body other than the one
// asked for that is not wholly built.
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { basename, delimiter, dirname, extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { BODIES, body, filesOf } from "./body.mjs";
import { bodyOf, isMotion } from "./library.mjs";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const target = join(root, "viewer", "public", "model");
rmSync(target, { recursive: true, force: true }); // none left of a body that is no longer built
mkdirSync(target, { recursive: true });

const shown = [];
let copied = 0;
for (const id of BODIES) {
  const { name, dist } = filesOf(id);
  const missing = (f) => {
    console.error(`missing ${dist}/${f}: build the ${id} model first`);
    process.exit(1);
  };
  if (!existsSync(join(root, dist, `${name}.json`))) {
    if (id === body) missing(`${name}.json`); // the body asked for; another one is shown where it is built
    continue;
  }
  const meta = JSON.parse(readFileSync(join(root, dist, `${name}.json`), "utf8"));
  const files = [meta.files.glb, meta.files.glbMeshopt, `${name}.json`, meta.files.notice];
  // the lighter model, when the metadata has one (its USDZ is not for the web)
  const lite = meta.variants?.lite?.files;
  if (lite) files.push(lite.glb, lite.glbMeshopt);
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
  for (const f of files) cpSync(join(root, dist, f), join(target, f));
  shown.push({ id, metadata: `${name}.json` });
  copied += files.length;
}
writeFileSync(join(target, "bodies.json"), JSON.stringify({ bodies: shown }) + "\n");
console.log(`copied ${copied} files to viewer/public/model/ (${shown.map(({ id }) => id).join(", ")})`);

const shelf = join(root, "viewer", "public", "library");
rmSync(shelf, { recursive: true, force: true }); // none left from a library before
const builds = BODIES.map((id) => join(root, filesOf(id).build, "library")).join(delimiter);
const folders = (process.env.VIEWER_LIBRARY ?? builds).split(delimiter).filter(Boolean);
const shelved = new Map(BODIES.map((id) => [id, []]));
const shelfOf = (id) => (id === BODIES[0] ? shelf : join(shelf, id));
for (const id of BODIES) mkdirSync(shelfOf(id), { recursive: true });
for (const folder of folders.map((f) => resolve(root, f))) {
  if (!existsSync(folder)) continue;
  const files = readdirSync(folder).filter((f) => extname(f) === ".json" && isMotion(join(folder, f)));
  for (const file of files.sort()) {
    const id = bodyOf(join(folder, file));
    const taken = shelved.get(id);
    if (!taken) continue; // a body this viewer has no model of
    // a name another folder took gets a number
    let name = file;
    for (let k = 2; taken.includes(name); k++) name = `${basename(file, ".json")}-${k}.json`;
    cpSync(join(folder, file), join(shelfOf(id), name));
    taken.push(name);
  }
}
for (const [id, files] of shelved) writeFileSync(join(shelfOf(id), "index.json"), JSON.stringify({ files }) + "\n");
const count = [...shelved.values()].flat().length;
if (count) console.log(`copied ${count} motion file${count > 1 ? "s" : ""} to viewer/public/library/`);
