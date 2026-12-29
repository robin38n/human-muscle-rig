import Activity from "@lucide/svelte/icons/activity";
import Blend from "@lucide/svelte/icons/blend";
import CaretsToAxisDashedVertical from "@lucide/svelte/icons/carets-to-axis-dashed-vertical";
import Crosshair from "@lucide/svelte/icons/crosshair";
import MoveHorizontal from "@lucide/svelte/icons/move-horizontal";
import type { Component } from "svelte";
import { type Key, percent, t } from "../i18n";
import type { Viewer } from "../state.svelte";

interface Show {
  id: string;
  icon: Component<{ size?: number; strokeWidth?: number }>;
  /** It paints the figure in a colour of its own. */
  colour: boolean;
  label: Key;
  /** Its key on the stage (ui/stagekeys.ts). */
  key?: string;
  note(viewer: Viewer): string;
  /** Why it cannot be switched on now; null where it can. */
  off?(viewer: Viewer): string | null;
  on(viewer: Viewer): boolean;
  set(viewer: Viewer, on: boolean): void;
}

/** What can be shown of the figure, each by a switch: on the rail over it, and in a phone's View tab. */
export const SHOWS: Show[] = [
  {
    id: "other-side",
    icon: CaretsToAxisDashedVertical,
    colour: false,
    label: "otherSide",
    key: "S",
    note: (viewer) => t(viewer.lang, "otherSideNote"),
    off: (viewer) => (viewer.editing ? t(viewer.lang, "notInJoints") : null),
    on: (viewer) => viewer.otherSide,
    set: (viewer, on) => viewer.setOtherSide(on),
  },
  {
    id: "use",
    icon: Activity,
    colour: true,
    label: "inUse",
    note: (viewer) => t(viewer.lang, viewer.figure.worksOut ? "inUseNote" : "inUseGivenNote"),
    on: (viewer) => viewer.useShown,
    set: (viewer, on) => viewer.setUseShown(on),
  },
  {
    id: "stretch",
    icon: MoveHorizontal,
    colour: true,
    label: "stretched",
    // longer than relaxed by this much counts as stretched
    note: (viewer) =>
      t(viewer.lang, "stretchedNote", { percent: percent(viewer.lang, viewer.figure.stretch.threshold - 1) }),
    on: (viewer) => viewer.stretchShown,
    set: (viewer, on) => viewer.setStretchShown(on),
  },
  {
    id: "deep",
    icon: Blend,
    colour: false,
    label: "deep",
    note: (viewer) => t(viewer.lang, "deepNote"),
    off(viewer) {
      if (viewer.solidOnly) return t(viewer.lang, viewer.compare ? "notInCompare" : "notOnLite");
      return viewer.mode === "normal" ? null : t(viewer.lang, "deepInModes");
    },
    on: (viewer) => viewer.deepShown,
    set: (viewer, on) => viewer.setDeepShown(on),
  },
  {
    id: "centre",
    icon: Crosshair,
    colour: false,
    label: "centre",
    note: (viewer) => t(viewer.lang, "centreNote"),
    on: (viewer) => viewer.scene.centre === "on",
    set: (viewer, on) => viewer.setScene({ centre: on ? "on" : "off" }),
  },
];
