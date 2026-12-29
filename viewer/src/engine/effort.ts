import type { Effort, Use } from "./meta";

export function sided<T>(given: Record<string, T>, known: { has(id: string): boolean }): Record<string, T> {
  const sides = (id: string) => (!known.has(id) && known.has(`${id}_r`) ? [`${id}_r`, `${id}_l`] : [id]);
  return Object.fromEntries(Object.entries(given).flatMap(([id, value]) => sides(id).map((each) => [each, value])));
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
