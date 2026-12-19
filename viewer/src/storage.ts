// What the viewer remembers between visits, in the browser's storage. Where storage is blocked, a choice lasts until the
// page is closed and the next visit starts as the first.

/** The value saved under `key` where it is one of `known`, else `fallback`. */
export function saved<T extends string>(key: string, known: readonly T[], fallback: T): T {
  try {
    const value = localStorage.getItem(key);
    if (known.includes(value as T)) return value as T;
  } catch {
    // storage blocked
  }
  return fallback;
}

/** Keep `value` under `key` for the next visit. */
export function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage blocked
  }
}
