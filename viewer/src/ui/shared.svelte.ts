// What the panel and the stage share, and what the panel keeps over a visit to another tab and, where storage
// allows, over a reload.

import { save } from "../storage";

const FOLDS_KEY = "hmr.folds";
const HINT_KEY = "hmr.keysHint";
const RAIL_KEY = "hmr.rail";

function stored<T>(key: string, fallback: T): T {
  try {
    const text = localStorage.getItem(key);
    return text ? (JSON.parse(text) as T) : fallback;
  } catch {
    return fallback; // storage blocked or unreadable: as at the first visit
  }
}

/** Which rows that fold are open, by list and row: the library's files in Poses and Moves, Anatomy's sections. */
export const folds = $state<Record<string, boolean>>(stored(FOLDS_KEY, {}));

export function setFold(id: string, open: boolean) {
  if (folds[id] === open) return;
  folds[id] = open;
  save(FOLDS_KEY, JSON.stringify($state.snapshot(folds)));
}

/** What is typed into the filters of the poses and of the moves. */
export const filters = $state({ poses: "", clips: "" });

/** The keyboard help dialog. */
export const help = $state({ open: false });

/** The dialog with the model's credit and licence, opened from the panel's foot. */
export const about = $state({ open: false });

/** The first-visit hint that names the keys: whether it was closed (or the help opened) once. */
export const hint = $state({ seen: stored(HINT_KEY, false) });

export function hintSeen() {
  hint.seen = true;
  save(HINT_KEY, JSON.stringify(true));
}

/** Whether the rail of tools over the figure was left unfolded in a normal window; unfolded at the first visit. */
export const railShown = () => stored<boolean>(RAIL_KEY, true) !== false;

export const rememberRail = (open: boolean) => save(RAIL_KEY, JSON.stringify(open));

/** The library on its way is not waited for (the cross of its bar): an open list goes without it. */
export const library = $state({ left: false });

/** A message for the status region that no change of the viewer's state says: copied, a file opened or not. */
export const said = $state({ text: "", n: 0 });

export function say(text: string) {
  said.text = text;
  said.n++;
}
