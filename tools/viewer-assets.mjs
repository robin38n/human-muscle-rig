// Copy the built model, its metadata and the notice into viewer/public/model/ (served and bundled by Vite).
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const files = ["human-muscle-rig.glb", "human-muscle-rig.meshopt.glb", "human-muscle-rig.json", "NOTICE.md"];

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
console.log(`copied ${files.length} files to viewer/public/model/`);
