// The colour theme and the scene options: chosen in the interface and remembered like the language.
import type { DebugState } from "./debug";
import { BACKGROUNDS, FLOORS, REFERENCE as BACKDROP, THEMES } from "./engine/backdrop";
import type { Background, Floor, Look, Theme } from "./engine/backdrop";
import { CENTRES } from "./engine/mass";
import type { Centre } from "./engine/mass";
import type { Key } from "./i18n";

/** What the stage shows: the backdrop, and whether the centre of mass is marked. */
export type StageLook = Look & { centre: Centre };

/** The picture of the verification shots: no centre of mass either. */
export const REFERENCE: StageLook = { ...BACKDROP, centre: "off" };

export const THEME_CHOICES = ["light", "dark", "system"] as const;
export type ThemeChoice = (typeof THEME_CHOICES)[number];

export interface SceneOptions {
  floor: Floor;
  background: Background;
  centre: Centre;
}

export const THEME_TEXT: Record<ThemeChoice, Key> = { light: "themeLight", dark: "themeDark", system: "themeSystem" };
export const FLOOR_TEXT: Record<Floor, Key> = { off: "floorOff", grid: "floorGrid" };
export const BACKGROUND_TEXT: Record<Background, Key> = { plain: "backgroundPlain", horizon: "backgroundHorizon" };
export const CENTRE_TEXT: Record<Centre, Key> = { off: "centreOff", on: "centreOn" };

// index.html reads the theme under the same key before the first paint
const KEYS = { theme: "hmr.theme", floor: "hmr.floor", background: "hmr.background", centre: "hmr.centre" };

function saved<T extends string>(key: string, known: readonly T[], fallback: T): T {
  try {
    const value = localStorage.getItem(key);
    if (known.includes(value as T)) return value as T;
  } catch {
    // storage blocked
  }
  return fallback;
}

/** The theme chosen last time, else the system's. */
export const startTheme = (): ThemeChoice => saved(KEYS.theme, THEME_CHOICES, "system");

/** The scene options chosen last time, else a grid floor in front of a plain background, the centre of mass not marked. */
export const startScene = (): SceneOptions => ({
  floor: saved(KEYS.floor, FLOORS, "grid"),
  background: saved(KEYS.background, BACKGROUNDS, "plain"),
  centre: saved(KEYS.centre, CENTRES, "off"),
});

export function remember(choice: Partial<{ theme: ThemeChoice } & SceneOptions>) {
  try {
    for (const [name, value] of Object.entries(choice)) localStorage.setItem(KEYS[name as keyof typeof KEYS], value);
  } catch {
    // storage blocked: the choice lasts until the page is closed
  }
}

const systemDark = () => matchMedia("(prefers-color-scheme: dark)");

export const resolveTheme = (choice: ThemeChoice): Theme =>
  choice === "system" ? (systemDark().matches ? "dark" : "light") : choice;

/** Calls back when the system changes between light and dark. */
/** Calls `changed` when the system's theme changes; returns what stops it. */
export function watchSystemTheme(changed: () => void): () => void {
  const query = systemDark();
  query.addEventListener("change", changed);
  return () => query.removeEventListener("change", changed);
}

/**
 * Theme and scene options a debug state asks for. A whole state that names none was copied before they
 * existed and showed the reference picture; a few parts of a state leave alone what they do not name.
 */
export function stateLook(state: Partial<DebugState>): Partial<StageLook> {
  const { about, theme, scene } = state;
  const look: Partial<StageLook> = about === undefined ? {} : { ...REFERENCE };
  if (theme && THEMES.includes(theme)) look.theme = theme;
  if (scene?.floor && FLOORS.includes(scene.floor)) look.floor = scene.floor;
  if (scene?.background && BACKGROUNDS.includes(scene.background)) look.background = scene.background;
  if (scene?.centre && CENTRES.includes(scene.centre)) look.centre = scene.centre;
  return look;
}
