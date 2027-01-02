import type { Effort, Use } from "./meta";

type Known = { has(id: string): boolean };

const sides = (name: string, known: Known) =>
  known.has(name) ? [name] : [`${name}_r`, `${name}_l`].filter((id) => known.has(id));

export function sided<T>(given: Record<string, T>, known: Known): Record<string, T> {
  return Object.fromEntries(
    Object.entries(given).flatMap(([name, value]) => {
      const found = sides(name, known);
      return (found.length ? found : [name]).map((id) => [id, value]);
    }),
  );
}

export function checkUse({ use = {}, effort = {} }: { use?: Use; effort?: Effort }, muscles: Known, at: string) {
  const used = new Set<string>();
  for (const muscle of Object.values(use).flatMap(Object.keys)) {
    const found = sides(muscle, muscles);
    if (!found.length) throw new Error(`${at}: use: '${muscle}' is no muscle`);
    if (found.some((id) => used.has(id))) throw new Error(`${at}: use: '${muscle}' is there twice`);
    for (const id of found) used.add(id);
  }
  for (const muscle of Object.keys(effort))
    if (!sides(muscle, used).length) throw new Error(`${at}: effort: '${muscle}' is not in \`use\``);
}

function changed(use: Use, change: (id: string, intensity: number) => number): Use {
  return Object.fromEntries(
    Object.entries(use).map(([role, ids]) => [
      role,
      Object.fromEntries(Object.entries(ids).map(([id, intensity]) => [id, change(id, intensity)])),
    ]),
  );
}

export function useAt(use: Use, effort: Effort, share: number): Use {
  return changed(use, (id, hardest) => {
    const course = effort[id];
    if (!course) return hardest;
    const at = Math.min(Math.max(share, 0), 1) * (course.length - 1);
    const [before, after] = [course[Math.floor(at)], course[Math.ceil(at)]];
    return (before + (after - before) * (at % 1)) / 100;
  });
}

const STEP = 0.004;

export function differ(one: Use | null, other: Use | null): boolean {
  if (one === other) return false;
  if (!one || !other || Object.keys(one).length !== Object.keys(other).length) return true;
  return Object.entries(one).some(([role, ids]) => {
    const there = other[role as keyof Use];
    const all = Object.entries(ids);
    if (!there || all.length !== Object.keys(there).length) return true;
    return all.some(([id, t]) => !(Math.abs(t - there[id]) < STEP));
  });
}
