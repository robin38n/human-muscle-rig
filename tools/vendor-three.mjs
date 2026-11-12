// Copy the three.js files the viewer needs into viewer/vendor/three/ (same relative layout as the package).
import { cpSync, mkdirSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "node_modules", "three");
const dst = join(root, "viewer", "vendor", "three");

const files = [
  "LICENSE",
  "build/three.module.js",
  "build/three.core.js",
  "examples/jsm/controls/OrbitControls.js",
  "examples/jsm/libs/meshopt_decoder.module.js",
  "examples/jsm/loaders/GLTFLoader.js",
  "examples/jsm/utils/BufferGeometryUtils.js",
  "examples/jsm/utils/SkeletonUtils.js",
];

rmSync(dst, { recursive: true, force: true });
for (const f of files) {
  mkdirSync(dirname(join(dst, f)), { recursive: true });
  cpSync(join(src, f), join(dst, f));
}
console.log(`vendored ${files.length} three.js files to viewer/vendor/three/`);
