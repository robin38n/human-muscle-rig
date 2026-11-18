// Roles of muscles and tendons in a movement, each shown in its own colour. The activation roles are the
// app's input; `stretched` can also come from the pose (engine/stretch.ts).
import type { Rgb } from "./meta";

/** In order of precedence: a structure with several roles shows the first. */
export const ROLES = ["drives", "assists", "holds", "stretched"] as const;
export type Role = (typeof ROLES)[number];

/** Suggested colours: one warm hue from strong to light for the activation, blue for the stretch. */
export const ROLE_COLORS: Record<Role, Rgb> = {
  drives: [232, 120, 10],
  assists: [245, 176, 65],
  holds: [234, 230, 124],
  stretched: [44, 114, 194],
};

/** Palette cells by role. */
export type Roles = Partial<Record<Role, Iterable<number>>>;

/** Colour of every cell that has a role. */
export function roleColors(roles: Roles): Map<number, Rgb> {
  const out = new Map<number, Rgb>();
  for (const role of ROLES) {
    for (const cell of roles[role] ?? []) if (!out.has(cell)) out.set(cell, ROLE_COLORS[role]);
  }
  return out;
}
