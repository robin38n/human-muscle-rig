import { keyTime } from "../engine/making";
import type { Key } from "../i18n";

export const seconds = (text: string) => (/^\s*\d*[.,]?\d+\s*$/.test(text) ? Number(text.replace(",", ".")) : NaN);

export function refusal(typed: number, after?: number): { text: Key; time?: string } | null {
  if (!Number.isFinite(typed)) return { text: "notATime" };
  const at = keyTime(typed);
  return after === at ? null : { text: "timeTaken", time: at.toFixed(2) };
}
