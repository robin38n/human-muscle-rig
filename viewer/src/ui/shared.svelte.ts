import { save } from "../storage";

const FOLDS_KEY = "hmr.folds";
const HINT_KEY = "hmr.keysHint";
const RAIL_KEY = "hmr.rail";

function stored<T extends boolean | Record<string, boolean>>(key: string, fallback: T): T {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(key)!);
    const fits = value !== null && !Array.isArray(value) && typeof value === typeof fallback;
    return fits ? (value as T) : fallback;
  } catch {
    return fallback;
  }
}

export const folds = $state<Record<string, boolean>>(stored(FOLDS_KEY, {}));

export function setFold(id: string, open: boolean) {
  if (folds[id] === open) return;
  folds[id] = open;
  save(FOLDS_KEY, JSON.stringify($state.snapshot(folds)));
}

export const filters = $state({ poses: "", clips: "" });

export const help = $state({ open: false });

export const about = $state({ open: false });

export const hint = $state({ seen: stored<boolean>(HINT_KEY, false) });

export function hintSeen() {
  hint.seen = true;
  save(HINT_KEY, JSON.stringify(true));
}

export const railShown = () => stored<boolean>(RAIL_KEY, true) !== false;

export const rememberRail = (open: boolean) => save(RAIL_KEY, JSON.stringify(open));

export const library = $state({ left: false });

export const said = $state({ text: "", n: 0 });

export function say(text: string) {
  said.text = text;
  said.n++;
}
