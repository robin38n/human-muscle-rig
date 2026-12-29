import type { BodyId } from "../bodies";
import type { Variant } from "../engine/meta";
import type { Key } from "../i18n";
import { PANES } from "./figure.svelte";

export type Layout = "one" | "models" | "sexes";

export interface PaneUse {
  figure: "this" | "other";
  variant: Variant;
  own: boolean;
  name: Key | null;
}

export function paneUses(layout: Layout, variant: Variant, body: BodyId): PaneUse[] {
  if (layout === "models") {
    return PANES.map((v, k) => ({ figure: "this", variant: v, own: true, name: k ? "modelLite" : "modelFull" }));
  }
  if (layout === "sexes") {
    const mine = body === "male" ? 0 : 1;
    return [0, 1].map((k) => ({
      figure: k === mine ? "this" : "other",
      variant,
      own: k === mine,
      name: k ? "sexFemale" : "sexMale",
    }));
  }
  return [{ figure: "this", variant, own: true, name: null }];
}

export function blocked(from: Layout, to: Layout): boolean {
  return from !== "one" && to !== "one" && from !== to;
}
