import type { Rgb } from "./meta";

export const ROLES = ["drives", "assists", "holds", "stretched"] as const;
export type Role = (typeof ROLES)[number];

export const ROLE_COLORS: Record<Role, Rgb> = {
  drives: [240, 100, 0],
  assists: [250, 180, 80],
  holds: [250, 245, 40],
  stretched: [44, 114, 194],
};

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

const WORK: Stop[] = [
  [0.04, [150, 152, 158]],
  [0.1, [204, 170, 146]],
  [0.3, [242, 172, 108]],
  [0.6, [246, 134, 44]],
  [1, ROLE_COLORS.drives],
];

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

export const workColor = (share: number): Rgb => along(WORK, share);

export const workRamp = (): string => ramp(WORK);

export function roleColor(role: Role, intensity = 1, atWork = false): Rgb {
  return along((atWork ? AT_WORK : PLAIN)[role], intensity);
}

export function atWorkRamp(role: Role): string {
  return ramp(AT_WORK[role]);
}

export type RoleCells = Iterable<number> | ReadonlyMap<number, number>;

export type Roles = Partial<Record<Role, RoleCells>>;

export function intensities(cells: RoleCells | undefined): Map<number, number> {
  if (cells instanceof Map) return new Map(cells);
  return new Map([...((cells as Iterable<number> | undefined) ?? [])].map((c) => [c, 1]));
}

export function roleColors(roles: Roles, atWork = false): Map<number, Rgb> {
  const out = new Map<number, Rgb>();
  for (const role of ROLES) {
    for (const [cell, intensity] of intensities(roles[role])) {
      if (!out.has(cell)) out.set(cell, roleColor(role, intensity, atWork));
    }
  }
  return out;
}
