import { nameOf } from "../debug";
import type { Origin } from "../state/files";

// The lists of poses and moves as the panel shows them and the keys on the stage step through them.

type Kind = "poses" | "clips";

/** Whether names match what is typed into a list's filter: every word of it, in any case, "_" read as a space. */
export function matches(filter: string, ...names: string[]): boolean {
  const words = filter.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const text = names.join(" ").toLowerCase().replaceAll("_", " ");
  return words.every((word) => text.includes(word));
}

/** The keys of one origin in a list: the open file, a file of the library, the examples. */
export interface Group {
  id: string;
  keys: string[];
}

/** The poses or clips of every origin that the filter leaves, by key; `name` is a key's name as shown. */
export function listed(origins: Origin[], kind: Kind, filter: string, name: (key: string) => string): Group[] {
  const kept = (key: string) => !filter.trim() || matches(filter, name(key), nameOf(key));
  return origins.map((o) => ({ id: o.id, keys: o[kind].filter(kept) })).filter((g) => g.keys.length);
}

/**
 * A list as its tab shows it: the origins the filter leaves (`shown`), among them the open file, the library's files
 * (`shelves`) and the examples, the number of entries before the filter, and the keys of an origin the filter leaves.
 */
export function shelved(origins: Origin[], kind: Kind, filter: string, name: (key: string) => string) {
  const kept = new Map(listed(origins, kind, filter, name).map((g) => [g.id, g.keys]));
  const shown = filter ? origins.filter((o) => kept.has(o.id)) : origins;
  return {
    shown,
    file: shown.find((o) => o.id === "file"),
    shelves: shown.filter((o) => o.id !== "file" && o.id !== "examples"),
    examples: shown.find((o) => o.id === "examples"),
    total: origins.reduce((n, o) => n + o[kind].length, 0),
    keysOf: (origin: Origin) => (filter ? (kept.get(origin.id) ?? []) : origin[kind]),
  };
}

/** A step through a list: to the next or previous entry, to the first of the next or previous origin, to an end. */
export type Step = { by: -1 | 1 } | { group: -1 | 1 } | { to: "first" | "last" };

/**
 * Where a step from `at` goes, or null where it goes nowhere (past an end). From an entry not in the list (none
 * shown, an own pose, the clip being made) forward goes to the first, back to the last. Back by origin goes to the
 * first entry of the origin `at` is in, and from there to the one before.
 */
export function stepTo(groups: Group[], at: string | null, step: Step): string | null {
  const all = groups.flatMap((g) => g.keys);
  if (!all.length) return null;
  const to = (key: string | undefined) => (key === undefined || key === at ? null : key);
  if ("to" in step) return to(step.to === "first" ? all[0] : all.at(-1));
  const i = at === null ? -1 : all.indexOf(at);
  if ("by" in step) return to(i < 0 ? (step.by > 0 ? all[0] : all.at(-1)) : all[i + step.by]);
  const g = i < 0 ? -1 : groups.findIndex((group) => group.keys.includes(at!));
  if (g < 0) return to(step.group > 0 ? groups[0].keys[0] : groups.at(-1)!.keys[0]);
  if (step.group < 0 && groups[g].keys[0] !== at) return to(groups[g].keys[0]);
  return to(groups[g + step.group]?.keys[0]);
}
