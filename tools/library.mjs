import { existsSync, readFileSync, readdirSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { BODIES } from "./body.mjs";

export const BAKED = ".json.deflate";
export const SKELETON = "skeleton.sha256";
const MOTION = new Set(["$schema", "body", "poses", "clips", "setups", "anchors"]);

function read(path) {
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return undefined;
  }
}

export function isMotion(path) {
  const data = read(path);
  if (data === undefined) return true;
  const poses = Object.values(data?.poses ?? {});
  return !!data && Object.keys(data).every((key) => MOTION.has(key)) && !poses.some((p) => p?.rotations);
}

export const bodyOf = (path) => read(path)?.body ?? BODIES[0];

const isBaked = (path) => {
  const frames = statSync(path).isDirectory() ? readdirSync(path, { withFileTypes: true }) : [];
  return frames.length > 0 && frames.every((file) => file.isFile() && file.name.endsWith(BAKED));
};

export function replaceable(frames) {
  if (existsSync(frames) && !isBaked(frames) && readdirSync(frames).length)
    throw new Error(`${frames} holds more than baked frames, so none take its place`);
  return frames;
}

export function forgetOthers(folder, moves) {
  return readdirSync(folder).filter((entry) => {
    const path = join(folder, entry);
    if (moves.has(entry.replace(/\.json$/, ""))) return false;
    if (!(entry.endsWith(".json") ? read(path) && isMotion(path) : isBaked(path))) return false;
    rmSync(path, { recursive: true });
    return true;
  });
}
