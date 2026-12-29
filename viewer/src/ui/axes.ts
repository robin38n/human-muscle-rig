import * as THREE from "three";
import { PRESETS, type Preset } from "../engine/navigate";
import { type Side, axesOf } from "../engine/sight";
import type { Key } from "../i18n";

export interface End {
  side: Preset;
  axis: "x" | "y" | "z";
  way: 1 | -1;
  label: Key;
}

export interface SeenEnd extends End {
  x: number;
  y: number;
  near: number;
  away: number;
}

const ENDS: readonly End[] = [
  { side: "left", axis: "x", way: 1, label: "axisLeft" },
  { side: "right", axis: "x", way: -1, label: "axisRight" },
  { side: "top", axis: "y", way: 1, label: "axisTop" },
  { side: "bottom", axis: "y", way: -1, label: "axisBottom" },
  { side: "front", axis: "z", way: 1, label: "axisFront" },
  { side: "back", axis: "z", way: -1, label: "axisBack" },
];

const { cos, hypot, round } = Math;
const { clamp, degToRad, radToDeg } = THREE.MathUtils;

export const REACH = 35;
const QUIET = 0.35;
const STRAIGHT = cos(degToRad(1));
const ALMOST = cos(degToRad(9));

export function endsFrom(side: Side): SeenEnd[] {
  const { right, up, out } = axesOf(side);
  return ENDS.map((end) => {
    const near = out[end.axis] * end.way;
    const [x, y] = [right[end.axis] * end.way * REACH, -up[end.axis] * end.way * REACH];
    return { ...end, x, y, near, away: clamp(-near / QUIET, 0, 1) };
  }).sort((a, b) => a.near - b.near);
}

export const endAt = (ends: SeenEnd[], at: { x: number; y: number; room: number }): SeenEnd | undefined =>
  ends.filter((end) => hypot(end.x - at.x, end.y - at.y) <= at.room).at(-1);

function sideOf({ side }: End, from: Side): { azimuth: number; elevation: number } {
  const { azimuth, elevation } = PRESETS[side];
  return { azimuth: elevation ? round(radToDeg(from.azimuth) / 90) * 90 : azimuth, elevation };
}

export function pressed(end: End, from: Side): { azimuth: number; elevation: number } {
  const there = axesOf(from).out[end.axis] * end.way > STRAIGHT;
  return sideOf(there ? ENDS.find((other) => other.axis === end.axis && other.way !== end.way)! : end, from);
}

export function settled(from: Side): { azimuth: number; elevation: number } | null {
  const front = endsFrom(from).at(-1)!;
  return front.near > ALMOST ? sideOf(front, from) : null;
}
