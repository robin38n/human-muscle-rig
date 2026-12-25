import * as THREE from "three";
import { PRESETS, type Preset } from "../engine/navigate";
import { type Side, axesOf } from "../engine/sight";
import type { Key } from "../i18n";

// The model's axes beside the figure, as the camera sees them (ui/ViewAxes.svelte): X to the figure's left, Y up and Z to
// its front, as in the model's files.

/** An end of an axis, by the side of the figure it points to. */
export interface End {
  side: Preset;
  axis: "x" | "y" | "z";
  /** Along the axis, or against it. */
  way: 1 | -1;
  label: Key;
}

/** An end as it is seen from a side. */
export interface SeenEnd extends End {
  /** Pixels from the middle of the symbol, `y` down. */
  x: number;
  y: number;
  /** 1 straight at whoever looks, 0 across, -1 straight away. */
  near: number;
  /** How far it has gone over to the quieter tone of what points away, from 0 to 1. */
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

/** Pixels from the middle to a knob that lies across: a drag as long turns by a radian, so that a knob goes with it. */
export const REACH = 35;
const QUIET = 0.35; // an end that points away by this much, some 20°, is all in the quieter tone
const STRAIGHT = cos(degToRad(1)); // an end as near as this points at the viewer
const ALMOST = cos(degToRad(9)); // and one as near as this is taken there when it is let go of

/** The ends as they are seen from a side, the farthest first: the order they are drawn in. */
export function endsFrom(side: Side): SeenEnd[] {
  const { right, up, out } = axesOf(side);
  return ENDS.map((end) => {
    const near = out[end.axis] * end.way;
    const [x, y] = [right[end.axis] * end.way * REACH, -up[end.axis] * end.way * REACH];
    return { ...end, x, y, near, away: clamp(-near / QUIET, 0, 1) };
  }).sort((a, b) => a.near - b.near);
}

/** The end whose knob a pointer is at, within `room` pixels of its middle: the front one of several. */
export const endAt = (ends: SeenEnd[], at: { x: number; y: number; room: number }): SeenEnd | undefined =>
  ends.filter((end) => hypot(end.x - at.x, end.y - at.y) <= at.room).at(-1);

/**
 * Where an end is looked at from, in degrees. From straight above and below the picture stays the way up it is, to the
 * nearest quarter of a turn.
 */
function sideOf({ side }: End, from: Side): { azimuth: number; elevation: number } {
  const { azimuth, elevation } = PRESETS[side];
  return { azimuth: elevation ? round(radToDeg(from.azimuth) / 90) * 90 : azimuth, elevation };
}

/** The side a press on an end leads to: its own, or from there the one across. */
export function pressed(end: End, from: Side): { azimuth: number; elevation: number } {
  const there = axesOf(from).out[end.axis] * end.way > STRAIGHT;
  return sideOf(there ? ENDS.find((other) => other.axis === end.axis && other.way !== end.way)! : end, from);
}

/** The side a turn by hand ends on where an end almost points at the viewer, or null. */
export function settled(from: Side): { azimuth: number; elevation: number } | null {
  const front = endsFrom(from).at(-1)!;
  return front.near > ALMOST ? sideOf(front, from) : null;
}
