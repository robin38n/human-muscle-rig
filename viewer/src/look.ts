import type { DebugState } from "./debug";
import { BACKGROUNDS, FLOORS, REFERENCE as BACKDROP, THEMES } from "./engine/backdrop";
import type { Background, Floor, Look, Theme } from "./engine/backdrop";
import { CENTRES } from "./engine/mass";
import type { Centre } from "./engine/mass";
import { SHADINGS } from "./engine/occlusion";
import type { Shading } from "./engine/occlusion";
import type { Key } from "./i18n";
import { save, saved } from "./storage";

export type StageLook = Look & { centre: Centre };

export const REFERENCE: StageLook = { ...BACKDROP, centre: "off" };

export const THEME_CHOICES = ["light", "dark", "system"] as const;
export type ThemeChoice = (typeof THEME_CHOICES)[number];

export interface SceneOptions {
  floor: Floor;
  background: Background;
  centre: Centre;
  shading: Shading;
}

export const THEME_TEXT: Record<ThemeChoice, Key> = { light: "themeLight", dark: "themeDark", system: "themeSystem" };
export const FLOOR_TEXT: Record<Floor, Key> = { off: "floorOff", shadow: "floorShadow", grid: "floorGrid" };
export const BACKGROUND_TEXT: Record<Background, Key> = { plain: "backgroundPlain", horizon: "backgroundHorizon" };
export const CENTRE_TEXT: Record<Centre, Key> = { off: "centreOff", on: "centreOn" };

const KEYS = { theme: "hmr.theme", floor: "hmr.floor", background: "hmr.background", centre: "hmr.centre" };

export const startTheme = (): ThemeChoice => saved(KEYS.theme, THEME_CHOICES, "system");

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

export function watchSystemTheme(changed: () => void): () => void {
  const query = systemDark();
  query.addEventListener("change", changed);
  return () => query.removeEventListener("change", changed);
}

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
