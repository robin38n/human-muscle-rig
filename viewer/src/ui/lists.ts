import { nameOf } from "../debug";
import { fold } from "../selection";
import type { Origin } from "../state/files";

type Kind = "poses" | "clips";

export function matches(filter: string, ...names: string[]): boolean {
  const words = fold(filter.trim()).split(/\s+/).filter(Boolean);
  const text = fold(names.join(" ")).replaceAll("_", " ");
  return words.every((word) => text.includes(word));
}

export interface Group {
  id: string;
  keys: string[];
}

export function ordered(origin: Origin, kind: Kind, name: (key: string) => string): string[] {
  const keys = origin[kind];
  return origin.mixed ? [...keys].sort((a, b) => name(a).localeCompare(name(b))) : keys;
}

export function listed(origins: Origin[], kind: Kind, filter: string, name: (key: string) => string): Group[] {
  const kept = (key: string) => !filter.trim() || matches(filter, name(key), nameOf(key));
  return origins.map((o) => ({ id: o.id, keys: ordered(o, kind, name).filter(kept) })).filter((g) => g.keys.length);
}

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

export function stepTo(groups: Group[], at: string | null, by: -1 | 1): string | null {
  const all = groups.flatMap((g) => g.keys);
  const i = at === null ? -1 : all.indexOf(at);
  return (i < 0 ? all.at(by > 0 ? 0 : -1) : all[i + by]) ?? null;
}
