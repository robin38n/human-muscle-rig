import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import type { Skin } from "./holds";
import type { Meta, MotionFile, Quat, Vec3 } from "./meta";

// What the pipeline has built, as the tests read it: null without it, and the tests on it skip.

/** A JSON file by its path in the repository. */
export const built = (path: string) => {
  const url = new URL(`../../../${path}`, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
/** A file that the metadata names. */
export const shipped = (file?: string) => (file ? built(`unreleased/dist/${file}`) : null);

export const meta: Meta | null = shipped("human-muscle-rig.json");
export const examples: MotionFile | null = shipped(meta?.files.motion);

/** The surfaces the pipeline rests the figure with. */
export function restedSurfaces(): Record<string, Skin> | null {
  const [held, floor] = [built("build/verify/holds.json"), built("build/verify/motion.json")];
  return held && floor ? { ...floor.surfaces, ...held.surfaces } : null;
}

// how far a figure placed here may lie from the pipeline's
export const METRES = 1e-4;
export const DEGREES = 0.01;
export const quat = (q: Quat) => new THREE.Quaternion(...q).normalize();
export const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));
export const metres = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
/** Numbers to 6 decimals, as the metadata writes them. */
export const rounded = <T>(value: T): T =>
  JSON.parse(JSON.stringify(value), (_, v) => (typeof v === "number" ? +v.toFixed(6) : v));
