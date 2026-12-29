// Roles of muscles and tendons in a movement, each shown in its own colour. The activation roles are the
// app's input; `stretched` can also come from the pose (engine/stretch.ts).
import type { Rgb } from "./meta";

/** In order of precedence: a structure with several roles shows the first. */
export const ROLES = ["drives", "assists", "holds", "stretched"] as const;
export type Role = (typeof ROLES)[number];

/** Suggested colours at full intensity: one warm hue from strong to light for the activation, blue for the stretch. */
export const ROLE_COLORS: Record<Role, Rgb> = {
  drives: [240, 100, 0],
  assists: [250, 180, 80],
  holds: [250, 245, 40],
  stretched: [44, 114, 194],
};

/**
 * Colours at intensity 0. The activation roles share theirs, so a muscle barely in use looks the same whatever
 * its role, and at the same intensity a stronger role is darker (ADR 63).
 */
export const ROLE_LIGHT: Record<Role, Rgb> = {
  drives: [255, 252, 135],
  assists: [255, 252, 135],
  holds: [255, 252, 135],
  stretched: [125, 180, 250],
};

type Stop = [intensity: number, color: Rgb];

const PLAIN = Object.fromEntries(
  ROLES.map((role): [Role, Stop[]] => [
    role,
    [
      [0, ROLE_LIGHT[role]],
      [1, ROLE_COLORS[role]],
    ],
  ]),
) as Record<Role, Stop[]>;

/**
 * The colours where the intensity is the work a muscle does at one moment of a clip: at rest it is almost as grey as the
 * muscles that take no part, and it lights up as it works. What lies between is not on the straight line, which runs
 * through brown. A muscle that assists or holds works less hard than one that drives, so it has its full colour earlier.
 */
const AT_WORK: Record<Role, Stop[]> = {
  drives: [
    [0, [178, 168, 160]],
    [0.3, [236, 184, 140]],
    [0.7, [246, 146, 60]],
    [1, ROLE_COLORS.drives],
  ],
  assists: [
    [0, [174, 170, 158]],
    [0.22, [222, 206, 158]],
    [0.52, [248, 202, 96]],
    [0.75, ROLE_COLORS.assists],
  ],
  holds: [
    [0, [170, 171, 160]],
    [0.2, [204, 203, 150]],
    [0.45, [234, 229, 106]],
    [0.65, ROLE_COLORS.holds],
  ],
  stretched: PLAIN.stretched,
};

/**
 * The colours of the work that is worked out (engine/work.ts), the same whatever a muscle does it for: from the grey of
 * the muscles to the full colour of one that drives. Ordinary movements take a third of what a muscle can do, so most of
 * the way lies there.
 */
const WORK: Stop[] = [
  [0.04, [150, 152, 158]],
  [0.1, [204, 170, 146]],
  [0.3, [242, 172, 108]],
  [0.6, [246, 134, 44]],
  [1, ROLE_COLORS.drives],
];

/** The least work that shows, and the least for which a muscle beneath others is looked for. */
export const LEAST_WORK = WORK[0][0];
export const CLEAR_WORK = 0.15;

function along(stops: Stop[], intensity: number): Rgb {
  const next = stops.findIndex(([at]) => at > intensity);
  if (next < 0) return stops.at(-1)![1];
  if (!next) return stops[0][1];
  const [[from, before], [to, after]] = stops.slice(next - 1);
  return [0, 1, 2].map((i) =>
    Math.round(before[i] + ((after[i] - before[i]) * (intensity - from)) / (to - from)),
  ) as Rgb;
}

const ramp = (stops: Stop[]) => {
  const full = stops.at(-1)![0];
  const list = stops.map(([at, color]) => `rgb(${color.join(" ")}) ${(100 * at) / full}%`);
  return `linear-gradient(to right, ${list.join(", ")})`;
};

/** The colour of a muscle that works at this share of what it can do. */
export const workColor = (share: number): Rgb => along(WORK, share);

/** Its colours from left to right, for the legend. */
export const workRamp = (): string => ramp(WORK);

/**
 * A role's colour at an intensity from 0 to 1: from its light colour to its full one, or `atWork` from the grey of a
 * muscle at rest.
 */
export function roleColor(role: Role, intensity = 1, atWork = false): Rgb {
  return along((atWork ? AT_WORK : PLAIN)[role], intensity);
}

/** A role's colours `atWork` from left to right, for the legend. */
export function atWorkRamp(role: Role): string {
  return ramp(AT_WORK[role]);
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

/** Colour of every cell that has a role, at its intensity; `atWork` as `roleColor` takes it. */
export function roleColors(roles: Roles, atWork = false): Map<number, Rgb> {
  const out = new Map<number, Rgb>();
  for (const role of ROLES) {
    for (const [cell, intensity] of intensities(roles[role])) {
      if (!out.has(cell)) out.set(cell, roleColor(role, intensity, atWork));
    }
  }
  return out;
}
