// Colours of the joint handles, the rows of the legend in the Joints tab and the words for a handle's position.
import type { Lang } from "../engine/meta";
import { type Axis, apart } from "../engine/position";
import type { Handle } from "../engine/solver";
import { type Key, t } from "../i18n";

/**
 * One colour per kind of joint, the same left and right. The arm runs through cool colours and the leg
 * through warm ones, each from dark at the trunk to light at the tip: the kinds then differ in lightness
 * too, which red-green colour blindness leaves intact. No red, which is the highlight on the figure.
 */
export const HANDLE_COLORS: Record<string, string> = {
  trunk: "#20252b",
  shoulder: "#5b2fc4",
  elbow: "#1c86e3",
  wrist: "#5fd4f4",
  hip: "#00a58c",
  knee: "#f08c00",
  ankle: "#ffd91a",
  toes: "#ffffff",
};

const TRUNK = new Set(["head", "neck", "chest", "pelvis"]);

export const handleColor = (part: string) => HANDLE_COLORS[TRUNK.has(part) ? "trunk" : part] ?? HANDLE_COLORS.trunk;

/** A handle that cannot be dragged: it stays where it is and only opens its rotations. */
export const isPivot = (handle: Handle) => handle.drag.length === 0;

/** What each axis of a handle's position is called. */
export const AXIS_LABEL: Record<Axis, Key> = { height: "posHeight", side: "posSide", front: "posFront" };

/** A length in metres as the whole centimetres the position sliders count in. */
export const toCm = (metres: number) => Math.round(metres * 100) || 0; // never -0

/** A range in metres as whole centimetres that leave nothing of it out. */
export const cmRange = ([low, high]: [number, number]): [number, number] => [
  Math.floor(low * 100),
  Math.ceil(high * 100),
];

/**
 * Whether a position reads differently from where it started. What the solver leaves over does not count,
 * so a joint that was put back is back even where the centimetre rounds the other way.
 */
export const moved = (now: number, start: number) => toCm(now) !== toCm(start) && apart(now, start);

/** One axis of a position in words: "89 cm", "18 cm right", "13 cm forward". */
export function placeText(lang: Lang, axis: Axis, metres: number): string {
  const cm = toCm(metres);
  if (axis === "height" || cm === 0) return t(lang, "cm", { n: cm }).replace("-", "−");
  const towards = axis === "side" ? (cm > 0 ? "cmLeft" : "cmRight") : cm > 0 ? "cmForward" : "cmBack";
  return t(lang, towards, { n: Math.abs(cm) });
}

/**
 * The first choices to start an own pose from: one way each of standing, lying, kneeling, supporting oneself and
 * hanging, with the holds and the equipment that come with it, so that a pose begun there stays on its feet, hands,
 * knee, back or bar while it is bent.
 */
export const STARTS = [
  "stand",
  "squat_stand",
  "supine_rest",
  "plank",
  "half_kneeling_stretch",
  "chin_up_hang",
  "wall_sit",
];

export interface JointRow {
  part: string;
  color: string;
  pivot: boolean;
  mid?: Handle;
  right?: Handle;
  left?: Handle;
}

/** The legend: a row per part in the order of the handles, the two sides of a pair together. */
export function jointRows(handles: Handle[]): JointRow[] {
  const rows = new Map<string, JointRow>();
  for (const h of handles) {
    const row = rows.get(h.part) ?? { part: h.part, color: handleColor(h.part), pivot: isPivot(h) };
    row[h.side === "r" ? "right" : h.side === "l" ? "left" : "mid"] = h;
    rows.set(h.part, row);
  }
  return [...rows.values()];
}

/** The handle nearest to a point of the stage. */
export function nearest(at: Record<string, [number, number]>, x: number, y: number): string | undefined {
  const far = ([, [hx, hy]]: [string, [number, number]]) => Math.hypot(hx - x, hy - y);
  return Object.entries(at).sort((a, b) => far(a) - far(b))[0]?.[0];
}
