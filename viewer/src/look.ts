// The colour theme and the scene options: chosen in the interface and remembered like the language.
import type { DebugState } from "./debug";
import { BACKGROUNDS, FLOORS, REFERENCE as BACKDROP, THEMES } from "./engine/backdrop";
import type { Background, Floor, Look, Theme } from "./engine/backdrop";
import { CENTRES } from "./engine/mass";
import type { Centre } from "./engine/mass";
import { SHADINGS } from "./engine/occlusion";
import type { Shading } from "./engine/occlusion";
import type { Key } from "./i18n";
import { save, saved } from "./storage";

/** What the stage shows: the backdrop, how the figure is shaded, and whether the centre of mass is marked. */
export type StageLook = Look & { centre: Centre };

/** The picture of the verification shots: no centre of mass either. */
export const REFERENCE: StageLook = { ...BACKDROP, centre: "off" };

export const THEME_CHOICES = ["light", "dark", "system"] as const;
export type ThemeChoice = (typeof THEME_CHOICES)[number];

export interface SceneOptions {
  floor: Floor;
  background: Background;
  centre: Centre;
  /** Not chosen: the finest that the graphics card keeps up with (engine/pace.ts). */
  shading: Shading;
}

export const THEME_TEXT: Record<ThemeChoice, Key> = { light: "themeLight", dark: "themeDark", system: "themeSystem" };
export const FLOOR_TEXT: Record<Floor, Key> = { off: "floorOff", shadow: "floorShadow", grid: "floorGrid" };
export const BACKGROUND_TEXT: Record<Background, Key> = { plain: "backgroundPlain", horizon: "backgroundHorizon" };
export const CENTRE_TEXT: Record<Centre, Key> = { off: "centreOff", on: "centreOn" };

// index.html reads the theme under the same key before the first paint
const KEYS = { theme: "hmr.theme", floor: "hmr.floor", background: "hmr.background", centre: "hmr.centre" };

/** The theme chosen last time, else the system's. */
export const startTheme = (): ThemeChoice => saved(KEYS.theme, THEME_CHOICES, "system");

/** The scene options chosen last time, else the studio with a grid on its floor, the centre of mass not marked. */
export const startScene = (): SceneOptions => ({
  floor: saved(KEYS.floor, FLOORS, "grid"),
  background: saved(KEYS.background, BACKGROUNDS, "horizon"),
  centre: saved(KEYS.centre, CENTRES, "off"),
  shading: SHADINGS[0],
});

export function remember(choice: Partial<{ theme: ThemeChoice } & Omit<SceneOptions, "shading">>) {
  for (const [name, value] of Object.entries(choice)) save(KEYS[name as keyof typeof KEYS], value);
}

const systemDark = () => matchMedia("(prefers-color-scheme: dark)");

export const resolveTheme = (choice: ThemeChoice): Theme =>
  choice === "system" ? (systemDark().matches ? "dark" : "light") : choice;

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
  if (scene?.shading && SHADINGS.includes(scene.shading)) look.shading = scene.shading;
  return look;
}
