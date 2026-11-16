// Colours of the joint handles and the rows of the legend in the Joints tab.
import type { Handle } from "../engine/solver";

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
