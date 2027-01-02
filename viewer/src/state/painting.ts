import type { Meta, Mode, Rgb, Use } from "../engine/meta";
import {
  CLEAR_WORK,
  LEAST_WORK,
  ROLES,
  type Role,
  type Roles,
  intensities,
  roleColors,
  workColor,
} from "../engine/roles";
import { paintedCells } from "../selection";

export interface Painted {
  mode: Mode;
  chosen: Partial<Record<Role, Record<string, number>>>;
  use: Use | null;
  atWork: boolean;
  stretched: ReadonlyMap<number, number>;
  work: Record<string, number>;
}

export interface Cells {
  cellOf: ReadonlyMap<string, number>;
  surfaceOf: Map<number, number[]>;
}

const adding =
  ({ mode }: Painted, { surfaceOf }: Cells) =>
  (cells: Map<number, number>, cell: number | undefined, t: number) => {
    if (cell === undefined) return;
    for (const c of paintedCells(new Set([cell]), mode, surfaceOf)) cells.set(c, Math.max(t, cells.get(c) ?? 0));
  };

export function rolesShown(painted: Painted, known: Cells): Roles {
  const add = adding(painted, known);
  const { chosen, use, stretched } = painted;
  return Object.fromEntries(
    ROLES.map((role) => {
      const cells = new Map<number, number>();
      for (const [id, t] of Object.entries(chosen[role] ?? {})) add(cells, known.cellOf.get(id), t);
      if (role === "stretched") for (const [c, t] of stretched) add(cells, c, t);
      else for (const [id, t] of Object.entries(use?.[role] ?? {})) add(cells, known.cellOf.get(id), t);
      return [role, cells];
    }),
  );
}

export function coloursShown(roles: Roles, painted: Painted, known: Cells): Map<number, Rgb> {
  const add = adding(painted, known);
  const colored = roleColors(roles, painted.atWork);
  const working = new Map<number, number>();
  for (const [id, t] of Object.entries(painted.work)) if (t > LEAST_WORK) add(working, known.cellOf.get(id), t);
  const { stretched, ...given } = roles;
  const [blue, taken] = [intensities(stretched), Object.values(given).map(intensities)];
  for (const [cell, t] of working)
    if (t >= (blue.get(cell) ?? 0) && !taken.some((cells) => cells.has(cell))) colored.set(cell, workColor(t));
  return colored;
}

export function glassOver(
  { patches = [] }: Meta,
  roles: Roles,
  { highlight, work }: { highlight: ReadonlySet<number>; work: Record<string, number> },
  cellOf: ReadonlyMap<string, number>,
): ReadonlySet<number> {
  const sought = new Set(highlight);
  for (const [id, t] of Object.entries(work)) if (t >= CLEAR_WORK) sought.add(cellOf.get(id)!);
  for (const role of ROLES) if (role !== "stretched") for (const c of intensities(roles[role]).keys()) sought.add(c);
  const over = patches.filter(({ deep }) => deep.some((id) => sought.has(cellOf.get(id) ?? -1)));
  const covers = (over.length ? over : patches).map(({ covering }) => cellOf.get(covering)!);
  return new Set(covers.filter((cell) => !highlight.has(cell)));
}
