// Which files of a library folder the viewer shows (tools/viewer-assets.mjs).
import { readFileSync } from "node:fs";

// a motion file in the public form, not the baked one `pipeline motion --out` writes beside it
const MOTION = new Set(["$schema", "poses", "clips", "setups", "anchors"]);

// one that is no JSON is taken, and the viewer says why it cannot show it
export function isMotion(path) {
  let data;
  try {
    data = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return true;
  }
  const poses = Object.values(data?.poses ?? {});
  return !!data && Object.keys(data).every((key) => MOTION.has(key)) && !poses.some((p) => p?.rotations);
}
