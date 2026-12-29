export function saved<T extends string>(key: string, known: readonly T[], fallback: T): T {
  try {
    const value = localStorage.getItem(key);
    if (known.includes(value as T)) return value as T;
  } catch {}
  return fallback;
}

export function save(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {}
}
