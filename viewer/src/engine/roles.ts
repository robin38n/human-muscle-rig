// Roles of muscles and tendons in a movement, each shown in its own colour. The activation roles are the
// app's input; `stretched` can also come from the pose (engine/stretch.ts).
import type { Rgb } from "./meta";

/** In order of precedence: a structure with several roles shows the first. */
export const ROLES = ["drives", "assists", "holds", "stretched"] as const;
export type Role = (typeof ROLES)[number];

/** Suggested colours at full intensity: one warm hue from strong to light for the activation, blue for the stretch. */
export const ROLE_COLORS: Record<Role, Rgb> = {
  drives: [232, 120, 10],
  assists: [245, 176, 65],
  holds: [234, 230, 124],
  stretched: [44, 114, 194],
};

/**
 * Colours at intensity 0. The activation roles share theirs, so a muscle barely in use looks the same whatever
 * its role, and at the same intensity a stronger role is darker (docs/DESIGN.md §11).
 */
export const ROLE_LIGHT: Record<Role, Rgb> = {
  drives: [255, 252, 135],
  assists: [255, 252, 135],
  holds: [255, 252, 135],
  stretched: [125, 180, 250],
};

/** A role's colour at an intensity from 0 to 1: from its light colour to its full one. */
export function roleColor(role: Role, intensity = 1): Rgb {
  const [light, full] = [ROLE_LIGHT[role], ROLE_COLORS[role]];
  return [0, 1, 2].map((i) => Math.round(light[i] + (full[i] - light[i]) * intensity)) as Rgb;
}

/** Cells of one role: a list, each at intensity 1, or each cell with its intensity. */
export type RoleCells = Iterable<number> | ReadonlyMap<number, number>;

/** Palette cells by role. */
export type Roles = Partial<Record<Role, RoleCells>>;

/** Cell → intensity of one role's cells. */
export function intensities(cells: RoleCells | undefined): Map<number, number> {
  if (cells instanceof Map) return new Map(cells);
  return new Map([...((cells as Iterable<number> | undefined) ?? [])].map((c) => [c, 1]));
}

/** Colour of every cell that has a role, at its intensity. */
export function roleColors(roles: Roles): Map<number, Rgb> {
  const out = new Map<number, Rgb>();
  for (const role of ROLES) {
    for (const [cell, intensity] of intensities(roles[role])) {
      if (!out.has(cell)) out.set(cell, roleColor(role, intensity));
    }
  }
  return out;
}
