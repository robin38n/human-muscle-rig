// Copy the built model, its metadata and the notice into viewer/assets/.
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const files = ["human-muscle-rig.glb", "human-muscle-rig.meshopt.glb", "human-muscle-rig.json", "NOTICE.md"];

mkdirSync(join(root, "viewer", "assets"), { recursive: true });
for (const f of files) {
  const from = join(root, "dist", f);
  if (!existsSync(from)) {
    console.error(`missing dist/${f}: build the model first`);
    process.exit(1);
  }
  cpSync(from, join(root, "viewer", "assets", f));
}
console.log(`copied ${files.length} files to viewer/assets/`);
