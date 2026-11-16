// The colour theme and the scene options: chosen in the interface and remembered like the language.
import type { DebugState } from "./debug";
import { BACKGROUNDS, FLOORS, REFERENCE, THEMES } from "./engine/backdrop";
import type { Background, Floor, Look, Theme } from "./engine/backdrop";
import type { Key } from "./i18n";

export { REFERENCE };

export const THEME_CHOICES = ["light", "dark", "system"] as const;
export type ThemeChoice = (typeof THEME_CHOICES)[number];

export interface SceneOptions {
  floor: Floor;
  background: Background;
}

export const THEME_TEXT: Record<ThemeChoice, Key> = { light: "themeLight", dark: "themeDark", system: "themeSystem" };
export const FLOOR_TEXT: Record<Floor, Key> = { off: "floorOff", grid: "floorGrid" };
export const BACKGROUND_TEXT: Record<Background, Key> = { plain: "backgroundPlain", horizon: "backgroundHorizon" };

// index.html reads the theme under the same key before the first paint
const KEYS = { theme: "hmr.theme", floor: "hmr.floor", background: "hmr.background" };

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

/** The scene options chosen last time, else a grid floor in front of a plain background. */
export const startScene = (): SceneOptions => ({
  floor: saved(KEYS.floor, FLOORS, "grid"),
  background: saved(KEYS.background, BACKGROUNDS, "plain"),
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
export function watchSystemTheme(changed: () => void) {
  systemDark().addEventListener("change", changed);
}

/**
 * Theme and scene options a debug state asks for. A whole state that names none was copied before they
 * existed and showed the reference picture; a few parts of a state leave alone what they do not name.
 */
export function stateLook(state: Partial<DebugState>): Partial<Look> {
  const { about, theme, scene } = state;
  const look: Partial<Look> = about === undefined ? {} : { ...REFERENCE };
  if (theme && THEMES.includes(theme)) look.theme = theme;
  if (scene?.floor && FLOORS.includes(scene.floor)) look.floor = scene.floor;
  if (scene?.background && BACKGROUNDS.includes(scene.background)) look.background = scene.background;
  return look;
}
