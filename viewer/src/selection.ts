// Pure helpers for highlighting and for the structure list.
import type { Group, Lang, Layer, Meta, Mode, Structure } from "./engine/meta";

/** All of `cells` on → all off; otherwise all on. */
export function toggleCells(current: ReadonlySet<number>, cells: number[]): Set<number> {
  const allOn = cells.every((c) => current.has(c));
  const next = new Set(current);
  for (const c of cells) {
    if (allOn) next.delete(c);
    else next.add(c);
  }
  return next;
}

/** Cell → cells of the structures that cover it (`surface`: the fascia over a hidden muscle). */
export function surfaceCells(meta: Meta): Map<number, number[]> {
  const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
  return new Map(meta.structures.map((s) => [s.cell, (s.surface ?? []).map((id) => cellOf.get(id)!)]));
}

/** Cells to paint: in the normal view a highlighted muscle that is covered lights its cover too. */
export function paintedCells(
  highlight: ReadonlySet<number>,
  mode: Mode,
  surfaceOf: Map<number, number[]>,
): ReadonlySet<number> {
  if (mode !== "normal") return highlight;
  return new Set([...highlight].flatMap((c) => [c, ...(surfaceOf.get(c) ?? [])]));
}

export interface GroupView {
  group: Group;
  members: Structure[];
  cells: number[];
}

/** Groups under the layer of their first structure, in metadata order; layers without groups are left out. */
export function groupsByLayer(meta: Meta): { layer: Layer; groups: GroupView[] }[] {
  const byId = new Map(meta.structures.map((s) => [s.id, s]));
  return meta.layers
    .map((layer) => ({
      layer,
      groups: meta.groups
        .filter((g) => byId.get(g.structures[0])?.layer === layer.id)
        .map((group) => {
          const members = group.structures.map((id) => byId.get(id)).filter((s) => s !== undefined);
          return { group, members, cells: members.map((s) => s.cell) };
        }),
    }))
    .filter((l) => l.groups.length > 0);
}

/** `side_bend_left` → `side bend left` */
export const label = (id: string) => id.replaceAll("_", " ");

const SIDE: Record<string, Record<Lang, string>> = {
  right: { en: "right", de: "rechts" },
  left: { en: "left", de: "links" },
};

/** Name in the language, with the side for paired structures. */
export function structureName(s: Structure, lang: Lang): string {
  const side = s.side ? SIDE[s.side]?.[lang] : undefined;
  return (s.names[lang] ?? s.names.en) + (side ? ` (${side})` : "");
}
