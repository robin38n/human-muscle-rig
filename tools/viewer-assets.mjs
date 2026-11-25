// Copy the built models, the metadata and the notice into viewer/public/model/ (served and bundled by Vite).
import { cpSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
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
