// The muscles a pose or clip uses (`use`) and how hard each works as a clip goes on (`effort`): docs/INTEGRATION.md,
// "Roles".
import type { Effort, Use } from "./meta";

/** What is given by structure id, for each side: an id without its side stands for both. `known`: the model's ids. */
export function sided<T>(given: Record<string, T>, known: { has(id: string): boolean }): Record<string, T> {
  const sides = (id: string) => (!known.has(id) && known.has(`${id}_r`) ? [`${id}_r`, `${id}_l`] : [id]);
  return Object.fromEntries(Object.entries(given).flatMap(([id, value]) => sides(id).map((each) => [each, value])));
}

/** The muscles in use as `change` gives each its intensity. */
function changed(use: Use, change: (id: string, intensity: number) => number): Use {
  return Object.fromEntries(
    Object.entries(use).map(([role, ids]) => [
      role,
      Object.fromEntries(Object.entries(ids).map(([id, intensity]) => [id, change(id, intensity)])),
    ]),
  );
}

/**
 * The muscles in use as hard as they work at a share of the clip's time (0 to 1), on the line between two steps of their
 * effort; one without any as at its hardest.
 */
export function useAt(use: Use, effort: Effort, share: number): Use {
  return changed(use, (id, hardest) => {
    const course = effort[id];
    if (!course) return hardest;
    const at = Math.min(Math.max(share, 0), 1) * (course.length - 1);
    const [before, after] = [course[Math.floor(at)], course[Math.ceil(at)]];
    return (before + (after - before) * (at % 1)) / 100;
  });
}

const STEP = 0.004; // of intensity: less does not change a colour

/** Whether the same muscles in use work so much harder or less hard that it shows, or others are in use. */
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
