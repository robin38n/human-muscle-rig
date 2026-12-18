import type { BodyId } from "../bodies";
import type { Variant } from "../engine/meta";
import type { Key } from "../i18n";
import { PANES } from "./figure.svelte";

/**
 * How the stage is split (engine/panes.ts lays the panes out): one figure; the two models of this body side by side;
 * the two bodies side by side. One comparison at a time.
 */
export type Layout = "one" | "models" | "sexes";

/** What a pane of a layout shows. */
export interface PaneUse {
  /** Whose figure it draws: this body's, or the other body's in the comparison of the sexes. */
  figure: "this" | "other";
  /** The model it draws. */
  variant: Variant;
  /** This body's pane: its handles and marks show there, and a click there marks or picks on its figure. */
  own: boolean;
  /** Its label, where the stage is split. */
  name: Key | null;
}

/** The panes of a layout: the full model first, or the male body first. `variant`: the model chosen. */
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

/** Whether `to` is shut while `from` is shown: one comparison at a time. */
export function blocked(from: Layout, to: Layout): boolean {
  return from !== "one" && to !== "one" && from !== to;
}
