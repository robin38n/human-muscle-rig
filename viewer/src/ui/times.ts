import { keyTime } from "../engine/making";
import type { Key } from "../i18n";

/** Seconds as typed in a time field, with a point or a comma; NaN for anything else. */
export const seconds = (text: string) => (/^\s*\d*[.,]?\d+\s*$/.test(text) ? Number(text.replace(",", ".")) : NaN);

/**
 * Why a time typed for a key was refused, given the time the key has after it, as the text that says so: not a number,
 * or another key at that time; null where it was taken.
 */
export function refusal(typed: number, after?: number): { text: Key; time?: string } | null {
  if (!Number.isFinite(typed)) return { text: "notATime" };
  const at = keyTime(typed);
  return after === at ? null : { text: "timeTaken", time: at.toFixed(2) };
}
