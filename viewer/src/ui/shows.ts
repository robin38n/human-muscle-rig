import Activity from "@lucide/svelte/icons/activity";
import Crosshair from "@lucide/svelte/icons/crosshair";
import MoveHorizontal from "@lucide/svelte/icons/move-horizontal";
import { percent, t } from "../i18n";
import type { Viewer } from "../state.svelte";

/** What can be shown on the figure, each by a switch: on the rail over it, and in a phone's View tab. */
export const SHOWS = [
  {
    id: "use",
    icon: Activity,
    colour: true,
    label: "inUse",
    note: (viewer: Viewer) => t(viewer.lang, "inUseNote"),
    on: (viewer: Viewer) => viewer.useShown,
    set: (viewer: Viewer, on: boolean) => viewer.setUseShown(on),
  },
  {
    id: "stretch",
    icon: MoveHorizontal,
    colour: true,
    label: "stretched",
    // longer than at rest by this much counts as stretched
    note: (viewer: Viewer) =>
      t(viewer.lang, "stretchedNote", { percent: percent(viewer.lang, viewer.figure.stretch.threshold - 1) }),
    on: (viewer: Viewer) => viewer.stretchShown,
    set: (viewer: Viewer, on: boolean) => viewer.setStretchShown(on),
  },
  {
    id: "centre",
    icon: Crosshair,
    colour: false,
    label: "centre",
    note: (viewer: Viewer) => t(viewer.lang, "centreNote"),
    on: (viewer: Viewer) => viewer.scene.centre === "on",
    set: (viewer: Viewer, on: boolean) => viewer.setScene({ centre: on ? "on" : "off" }),
  },
] as const;
