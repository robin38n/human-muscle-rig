// Which files of a library folder the viewer shows, and for which body (tools/viewer-assets.mjs).
import { readFileSync } from "node:fs";
import { BODIES } from "./body.mjs";

// a motion file in the public form, not the baked one `pipeline motion --out` writes beside it
export const BAKED = ".json.deflate"; // a clip's frames (docs/INTEGRATION.md, "Compact clip files"), after its name
export const SKELETON = "skeleton.sha256"; // the key of the skeleton a folder's frames were baked on
const MOTION = new Set(["$schema", "body", "poses", "clips", "setups", "anchors"]);

function read(path) {
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return undefined;
  }
}

// one that is no JSON is taken, and the viewer says why it cannot show it
export function isMotion(path) {
  const data = read(path);
  if (data === undefined) return true;
  const poses = Object.values(data?.poses ?? {});
  return !!data && Object.keys(data).every((key) => MOTION.has(key)) && !poses.some((p) => p?.rotations);
}

// the body a motion file is written on: the male one where it names none
export const bodyOf = (path) => read(path)?.body ?? BODIES[0];
