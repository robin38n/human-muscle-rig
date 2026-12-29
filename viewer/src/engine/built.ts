import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import type { Skin } from "./holds";
import type { Meta, MotionFile, Quat, Vec3 } from "./meta";

export const built = (path: string) => {
  const url = new URL(`../../../${path}`, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
export const shipped = (file?: string) => (file ? built(`unreleased/dist/${file}`) : null);

export const meta: Meta | null = shipped("human-muscle-rig.json");
export const examples: MotionFile | null = shipped(meta?.files.motion);

export function restedSurfaces(): Record<string, Skin> | null {
  const [held, floor] = [built("build/verify/holds.json"), built("build/verify/motion.json")];
  return held && floor ? { ...floor.surfaces, ...held.surfaces } : null;
}

export const METRES = 1e-4;
export const DEGREES = 0.01;
export const quat = (q: Quat) => new THREE.Quaternion(...q).normalize();
export const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));
export const metres = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
export const rounded = <T>(value: T): T =>
  JSON.parse(JSON.stringify(value), (_, v) => (typeof v === "number" ? +v.toFixed(6) : v));
