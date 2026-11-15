// Pure helpers for highlighting, the structure list, search and the selection chips.
import type { Group, Lang, Meta, Mode, Region, Structure } from "./engine/meta";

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
  layer: string; // layer of its first structure
  members: Structure[];
  cells: number[];
}

export function groupViews(meta: Meta): GroupView[] {
  const byId = new Map(meta.structures.map((s) => [s.id, s]));
  return meta.groups.map((group) => {
    const members = group.structures.map((id) => byId.get(id)).filter((s) => s !== undefined);
    return { group, layer: members[0]?.layer ?? "", members, cells: members.map((s) => s.cell) };
  });
}

export interface Section {
  key: string; // a region for muscles, otherwise a layer
  kind: "region" | "layer";
  groups: GroupView[];
}

const REGIONS: Region[] = ["upper_body", "core", "lower_body", "whole_body"];

/** Muscle groups by body region, then one section per other layer; empty sections are left out. */
export function sections(meta: Meta, views: GroupView[]): Section[] {
  const muscles = REGIONS.map((key) => ({
    key,
    kind: "region" as const,
    groups: views.filter((v) => v.layer === "muscles" && v.group.region === key),
  }));
  const others = meta.layers
    .filter((l) => l.id !== "muscles")
    .map((l) => ({ key: l.id, kind: "layer" as const, groups: views.filter((v) => v.layer === l.id) }));
  return [...muscles, ...others].filter((s) => s.groups.length > 0);
}

/** Lower case without accents, so "hufte" finds "Hüfte" and "gesass" finds "Gesäß". */
export const fold = (s: string) => s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().replaceAll("ß", "ss");

const matches = (names: Group["names"], words: string[]) => {
  const text = fold([names.en, names.de, names.la].filter(Boolean).join(" "));
  return words.every((w) => text.includes(w));
};

/** Groups and structures whose English, German or Latin name contains every word of the query. */
export function search(meta: Meta, views: GroupView[], query: string) {
  const words = fold(query).split(/\s+/).filter(Boolean);
  if (!words.length) return { groups: [], structures: [] };
  return {
    groups: views.filter((v) => matches(v.group.names, words)),
    structures: meta.structures.filter((s) => matches(s.names, words)),
  };
}

export type Chip = { kind: "group"; view: GroupView } | { kind: "structure"; structure: Structure };

/** The highlight as chips: a whole group as one chip, the rest structure by structure. */
export function chips(meta: Meta, views: GroupView[], highlight: ReadonlySet<number>): Chip[] {
  const covered = new Set<number>();
  const out: Chip[] = [];
  for (const view of views) {
    if (view.cells.length > 1 && view.cells.every((c) => highlight.has(c) && !covered.has(c))) {
      out.push({ kind: "group", view });
      view.cells.forEach((c) => covered.add(c));
    }
  }
  for (const s of meta.structures) {
    if (highlight.has(s.cell) && !covered.has(s.cell)) out.push({ kind: "structure", structure: s });
  }
  return out;
}

const SIDE: Record<string, Record<Lang, string>> = {
  right: { en: "right", de: "rechts" },
  left: { en: "left", de: "links" },
};

/** Name in the language, with the side for paired structures. */
export function structureName(s: Structure, lang: Lang): string {
  const side = s.side ? SIDE[s.side]?.[lang] : undefined;
  return (s.names[lang] ?? s.names.en) + (side ? ` (${side})` : "");
}

export const groupName = (g: Group, lang: Lang) => g.names[lang] ?? g.names.en;
