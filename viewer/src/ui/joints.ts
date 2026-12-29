import type { Lang } from "../engine/meta";
import { type Axis, apart } from "../engine/position";
import type { Handle } from "../engine/solver";
import { type Key, t } from "../i18n";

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

export const isPivot = (handle: Handle) => handle.drag.length === 0;

export const AXIS_LABEL: Record<Axis, Key> = { height: "posHeight", side: "posSide", front: "posFront" };

export const toCm = (metres: number) => Math.round(metres * 100) || 0;

export const cmRange = ([low, high]: [number, number]): [number, number] => [
  Math.floor(low * 100),
  Math.ceil(high * 100),
];

export const moved = (now: number, start: number) => toCm(now) !== toCm(start) && apart(now, start);

export function placeText(lang: Lang, axis: Axis, metres: number): string {
  const cm = toCm(metres);
  if (axis === "height" || cm === 0) return t(lang, "cm", { n: cm }).replace("-", "−");
  const towards = axis === "side" ? (cm > 0 ? "cmLeft" : "cmRight") : cm > 0 ? "cmForward" : "cmBack";
  return t(lang, towards, { n: Math.abs(cm) });
}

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

export function jointRows(handles: Handle[]): JointRow[] {
  const rows = new Map<string, JointRow>();
  for (const h of handles) {
    const row = rows.get(h.part) ?? { part: h.part, color: handleColor(h.part), pivot: isPivot(h) };
    row[h.side === "r" ? "right" : h.side === "l" ? "left" : "mid"] = h;
    rows.set(h.part, row);
  }
  return [...rows.values()];
}

export function nearest(at: Record<string, [number, number]>, x: number, y: number): string | undefined {
  const far = ([, [hx, hy]]: [string, [number, number]]) => Math.hypot(hx - x, hy - y);
  return Object.entries(at).sort((a, b) => far(a) - far(b))[0]?.[0];
}
