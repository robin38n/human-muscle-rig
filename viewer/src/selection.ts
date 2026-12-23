// Pure helpers for highlighting, the structure list, search and the selection chips.
import {
  type Group,
  type Head,
  type Lang,
  type Meta,
  type Mode,
  type Patch,
  type Region,
  type Structure,
  type Variant,
  layersOf,
} from "./engine/meta";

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

/**
 * What a click on a patch cell toggles: the structures it stands for that are highlighted, so that a click on a red
 * patch takes the red away; otherwise the covering structure, which is what the patch is painted as.
 */
export function patchPick(patch: Patch, cellOf: ReadonlyMap<string, number>, highlight: ReadonlySet<number>): number[] {
  const cells = [patch.covering, ...patch.deep].map((id) => cellOf.get(id)).filter((c) => c !== undefined);
  const lit = cells.filter((c) => highlight.has(c));
  return lit.length ? lit : cells.slice(0, 1);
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

/**
 * Ids of the structures the model drawn shows (or the models, in the comparison): those with surface of their own there
 * (`variants`; without it, both), and the deep ones of their patches, which only show through the surface of others.
 * With the plain head those it stands for are not among them.
 */
export function shownOn(meta: Meta, models: Variant | readonly Variant[], head: Head = "face"): Set<string> {
  const drawn = [models].flat();
  const on = (list: readonly Variant[]) => list.some((v) => drawn.includes(v));
  const shown = new Set(meta.structures.filter((s) => !s.variants || on(s.variants)).map((s) => s.id));
  for (const patch of meta.patches ?? []) if (on(patch.variants)) patch.deep.forEach((id) => shown.add(id));
  if (head === "plain") meta.plainHead?.replaces.forEach((id) => shown.delete(id));
  return shown;
}

export interface GroupView {
  group: Group;
  layer: string; // layer of its first structure
  members: Structure[];
  cells: number[];
}

/** The groups with the members in `shown` (all when omitted); a group left without any is dropped. */
export function groupViews(meta: Meta, shown?: ReadonlySet<string>): GroupView[] {
  const byId = new Map(meta.structures.map((s) => [s.id, s]));
  return meta.groups
    .map((group) => {
      const members = group.structures
        .filter((id) => !shown || shown.has(id))
        .map((id) => byId.get(id))
        .filter((s) => s !== undefined);
      return { group, layer: members[0]?.layer ?? "", members, cells: members.map((s) => s.cell) };
    })
    .filter((view) => !shown || view.members.length > 0);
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
  const others = layersOf(meta)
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
export function search(meta: Meta, views: GroupView[], query: string, shown?: ReadonlySet<string>) {
  const words = fold(query).split(/\s+/).filter(Boolean);
  if (!words.length) return { groups: [], structures: [] };
  return {
    groups: views.filter((v) => matches(v.group.names, words)),
    structures: meta.structures.filter((s) => (!shown || shown.has(s.id)) && matches(s.names, words)),
  };
}

/** Group names by structure id, for the line under a single structure in the search results. */
export function groupNames(views: GroupView[], lang: Lang): Map<string, string> {
  const byStructure = new Map<string, string[]>();
  for (const view of views) {
    for (const s of view.members)
      byStructure.set(s.id, [...(byStructure.get(s.id) ?? []), groupName(view.group, lang)]);
  }
  return new Map([...byStructure].map(([id, names]) => [id, names.join(", ")]));
}

/**
 * What the search list shows: the matching groups, then the matching single structures as rows. A structure that
 * is all there is to a matching group (one row, e.g. a pair) is left out of the second part: the group row
 * above it selects the same cells, so listing both would only repeat it.
 */
export function searchResults(meta: Meta, views: GroupView[], query: string, shown?: ReadonlySet<string>) {
  const found = search(meta, views, query, shown);
  const covered = new Set(
    found.groups.filter((v) => pairRows(v.members).length === 1).flatMap((v) => v.members.map((s) => s.id)),
  );
  return { groups: found.groups, rows: pairRows(found.structures.filter((s) => !covered.has(s.id))) };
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

/** Name in the language, without the side. */
export const plainName = (s: Structure, lang: Lang) => s.names[lang] ?? s.names.en;

/** Name in the language, with the side for paired structures. */
export function structureName(s: Structure, lang: Lang): string {
  const side = s.side ? SIDE[s.side]?.[lang] : undefined;
  return plainName(s, lang) + (side ? ` (${side})` : "");
}

export const groupName = (g: Group, lang: Lang) => g.names[lang] ?? g.names.en;

/** One line of the list: a structure, or the right and left of a pair together. */
export interface Row {
  key: string;
  first: Structure; // both sides carry the same names
  right?: Structure;
  left?: Structure;
  cells: number[];
}

/** A row per structure, in the given order; a pair shares one row where both sides are in the list. */
export function pairRows(structures: Structure[]): Row[] {
  const byId = new Map(structures.map((s) => [s.id, s]));
  const used = new Set<string>();
  const rows: Row[] = [];
  for (const s of structures) {
    if (used.has(s.id)) continue;
    const other = s.mirror ? byId.get(s.mirror) : undefined;
    const members = other && !used.has(other.id) ? [s, other] : [s];
    members.forEach((m) => used.add(m.id));
    rows.push({
      key: s.id,
      first: s,
      right: members.find((m) => m.side === "right"),
      left: members.find((m) => m.side === "left"),
      cells: members.map((m) => m.cell),
    });
  }
  return rows;
}

export type Lit = "none" | "some" | "all";

/** How much of `cells` is highlighted. */
export function litState(cells: number[], highlight: ReadonlySet<number>): Lit {
  const on = cells.filter((c) => highlight.has(c)).length;
  return on === 0 ? "none" : on === cells.length ? "all" : "some";
}

export interface ChipLabel {
  key: string;
  name: string;
  cells: number[];
}

/** The chips by when they were picked, the last first: `highlight` keeps the order its cells came in. */
export function newestFirst(labels: ChipLabel[], highlight: ReadonlySet<number>): ChipLabel[] {
  const at = new Map([...highlight].map((cell, i) => [cell, i]));
  const picked = (label: ChipLabel) => Math.max(...label.cells.map((cell) => at.get(cell) ?? -1));
  return [...labels].sort((a, b) => picked(b) - picked(a));
}

/** The chips as shown: a group by its name, both sides of a pair as one chip without the side. */
export function chipLabels(meta: Meta, views: GroupView[], highlight: ReadonlySet<number>, lang: Lang): ChipLabel[] {
  const list = chips(meta, views, highlight);
  const groups = list
    .filter((c) => c.kind === "group")
    .map(({ view }) => ({ key: `g:${view.group.id}`, name: groupName(view.group, lang), cells: view.cells }));
  const rows = pairRows(list.filter((c) => c.kind === "structure").map((c) => c.structure));
  return [
    ...groups,
    ...rows.map((row) => ({
      key: `s:${row.key}`,
      name: row.cells.length > 1 ? plainName(row.first, lang) : structureName(row.first, lang),
      cells: row.cells,
    })),
  ];
}
