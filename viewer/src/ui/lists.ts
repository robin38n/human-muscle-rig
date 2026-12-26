import { nameOf } from "../debug";
import { fold } from "../selection";
import type { Origin } from "../state/files";

// The lists of poses and moves as the panel shows them and the keys on the stage step through them.

type Kind = "poses" | "clips";

/** Whether names match what is typed into a list's filter: every word of it, in any case, "_" read as a space. */
export function matches(filter: string, ...names: string[]): boolean {
  const words = fold(filter.trim()).split(/\s+/).filter(Boolean);
  const text = fold(names.join(" ")).replaceAll("_", " ");
  return words.every((word) => text.includes(word));
}

/** The keys of one origin in a list: the open file, a file of the library, the examples. */
export interface Group {
  id: string;
  keys: string[];
}

/** The keys of an origin in the order they are listed: as its file has them, a mixed one's by the name shown. */
export function ordered(origin: Origin, kind: Kind, name: (key: string) => string): string[] {
  const keys = origin[kind];
  return origin.mixed ? [...keys].sort((a, b) => name(a).localeCompare(name(b))) : keys;
}

/** The poses or clips of every origin that the filter leaves, by key; `name` is a key's name as shown. */
export function listed(origins: Origin[], kind: Kind, filter: string, name: (key: string) => string): Group[] {
  const kept = (key: string) => !filter.trim() || matches(filter, name(key), nameOf(key));
  return origins.map((o) => ({ id: o.id, keys: ordered(o, kind, name).filter(kept) })).filter((g) => g.keys.length);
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
    keysOf: (origin: Origin) => kept.get(origin.id) ?? [],
  };
}

/**
 * The entry before (-1) or after (1) `at`, or null past an end. From one not in the list (none shown, an own pose, the clip
 * being made) forward goes to the first, back to the last.
 */
export function stepTo(groups: Group[], at: string | null, by: -1 | 1): string | null {
  const all = groups.flatMap((g) => g.keys);
  const i = at === null ? -1 : all.indexOf(at);
  return (i < 0 ? all.at(by > 0 ? 0 : -1) : all[i + by]) ?? null;
}
