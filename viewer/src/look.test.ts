import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ABOUT, type DebugState } from "./debug";
import { STAGE, THEMES, TONES } from "./engine/backdrop";
import { INK, PAPER } from "./engine/mass";
import { HIGHLIGHT } from "./engine/palette";
import { ROLE_COLORS, ROLE_LIGHT } from "./engine/roles";
import { REFERENCE, remember, resolveTheme, startScene, startTheme, stateLook } from "./look";
import { VISION, distance, luminance } from "./vision";

function storage(entries: Record<string, string> = {}) {
  const map = new Map(Object.entries(entries));
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => map.get(key) ?? null,
    setItem: (key: string, value: string) => void map.set(key, value),
  });
  return map;
}

afterEach(() => vi.unstubAllGlobals());

describe("remembered look", () => {
  it("returns what was chosen last time", () => {
    const map = storage();
    remember({ theme: "dark" });
    remember({ floor: "shadow", background: "plain", centre: "on" });
    expect(Object.fromEntries(map)).toEqual({
      "hmr.theme": "dark",
      "hmr.floor": "shadow",
      "hmr.background": "plain",
      "hmr.centre": "on",
    });
    expect(startTheme()).toBe("dark");
    expect(startScene()).toEqual({ floor: "shadow", background: "plain", centre: "on", shading: "fine" });
  });

  it("reads the theme in index.html under the same key before the first paint", () => {
    const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
    expect(html).toContain('localStorage.getItem("hmr.theme")');
  });

  it("ignores saved values it does not know", () => {
    storage({ "hmr.theme": "sepia", "hmr.floor": "marble", "hmr.background": "plain", "hmr.centre": "maybe" });
    expect(startTheme()).toBe("system");
    expect(startScene()).toEqual({ floor: "grid", background: "plain", centre: "off", shading: "fine" });
  });

  it("works without storage", () => {
    const blocked = () => {
      throw new Error("blocked");
    };
    vi.stubGlobal("localStorage", { getItem: blocked, setItem: blocked });
    expect(startTheme()).toBe("system");
    expect(() => remember({ theme: "dark" })).not.toThrow();
  });

  it("follows the system only when asked to", () => {
    for (const dark of [true, false]) {
      vi.stubGlobal("matchMedia", () => ({ matches: dark }));
      expect(resolveTheme("system")).toBe(dark ? "dark" : "light");
      expect(resolveTheme("light")).toBe("light");
      expect(resolveTheme("dark")).toBe("dark");
    }
  });
});

describe("look of a debug state", () => {
  it("is what the state names, and the reference picture for one copied before theme and scene existed", () => {
    const old: Partial<DebugState> = { about: ABOUT, mode: "normal" };
    expect(stateLook(old)).toEqual(REFERENCE);
    expect(REFERENCE).toEqual({
      ...{ theme: "light", floor: "off", background: "plain" },
      ...{ centre: "off", shading: "baked" },
    });
    const scene = { floor: "grid", background: "horizon", centre: "on", shading: "coarse" } as const;
    expect(stateLook({ ...old, theme: "dark", scene })).toEqual({ theme: "dark", ...scene });
    const { centre, shading, ...before } = scene;
    expect(stateLook({ ...old, theme: "dark", scene: before as DebugState["scene"] })).toEqual({
      theme: "dark",
      ...before,
      centre: "off",
      shading: "baked",
    });
    expect(
      stateLook({ ...old, theme: "sepia", scene: { floor: "marble", centre: "maybe", shading: "traced" } } as never),
    ).toEqual(REFERENCE);
  });

  it("leaves alone what a few parts of a state do not name", () => {
    expect(stateLook({ mode: "xray" })).toEqual({});
    expect(stateLook({ theme: "dark" })).toEqual({ theme: "dark" });
    const scene = { floor: "off", background: "horizon", centre: "on", shading: "fine" } as const;
    expect(stateLook({ scene })).toEqual(scene);
    expect(stateLook({ scene: { floor: "off", background: "horizon" } as DebugState["scene"] })).toEqual({
      floor: "off",
      background: "horizon",
    });
  });
});

const css = readFileSync(new URL("./styles/base.css", import.meta.url), "utf8");
function variables(selector: string): Record<string, string> {
  const block = css.slice(css.indexOf(`\n${selector} {`)).split("\n}")[0];
  return Object.fromEntries([...block.matchAll(/^ {2}--([\w-]+): ([^;]+);/gm)].map((m) => [m[1], m[2]]));
}
const light = variables(":root");
const COLORS = { light, dark: { ...light, ...variables(':root[data-theme="dark"]') } };

type Rgb = number[];

function rgb(color: string, ground?: Rgb): Rgb {
  if (color.startsWith("#")) {
    const hex = color.length === 4 ? [...color.slice(1)].map((c) => c + c).join("") : color.slice(1);
    return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
  }
  const [r, g, b, a] = color.match(/[\d.]+/g)!.map(Number);
  return [r, g, b].map((c, i) => c * a + ground![i] * (1 - a));
}

function contrast(a: Rgb, b: Rgb) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

it("gives a phone's text the 16px below which iOS zooms into a field that takes focus", () => {
  const phone = readFileSync(new URL("./styles/phone.css", import.meta.url), "utf8");
  expect(Number(/--text: (\d+)px/.exec(phone)?.[1])).toBeGreaterThanOrEqual(16);
});

describe.each(THEMES)("%s theme", (theme) => {
  const color = COLORS[theme];

  const TEXT: [text: string, under: string[]][] = [
    ["ink", ["surface", "fill", "fill-hover", "stage", "accent-soft", "accent-soft-hover"]],
    ["ink-2", ["surface", "fill", "fill-hover", "stage"]],
    ["ink-3", ["surface", "fill", "fill-hover", "accent-soft", "accent-soft-hover"]],
    ["on-ink", ["ink", "ink-hover", "ink-press"]],
    ["on-ink-2", ["ink"]],
    ["on-accent", ["accent"]],
  ];

  it.each(TEXT)("keeps text in --%s readable (WCAG AA)", (text, under) => {
    for (const ground of under) {
      expect(contrast(rgb(color[text]), rgb(color[ground])), `--${text} on --${ground}`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("keeps the accent, which is the highlight on the figure, visible as a mark", () => {
    expect(color.accent).toBe(light.accent);
    expect(rgb(color.accent)).toEqual(HIGHLIGHT);
    for (const ground of ["surface", "fill", "accent-soft"]) {
      expect(contrast(rgb(color.accent), rgb(color[ground])), `--accent on --${ground}`).toBeGreaterThanOrEqual(3);
    }
  });

  it("keeps the edge of an unchecked box and an off switch visible (WCAG 1.4.11)", () => {
    expect(contrast(rgb(color["line-control"]), rgb(color.surface))).toBeGreaterThanOrEqual(3);
  });

  it("sets a joint handle apart from the stage and the panel", () => {
    expect(color.handle).toBe(light.handle);
    for (const name of ["stage", "surface", "fill"]) {
      const ground = rgb(color[name]);
      const disc = contrast(rgb(color.handle), ground);
      const hairline = contrast(rgb(color["handle-line"], ground), ground);
      expect(Math.max(disc, hairline), `handle on --${name}`).toBeGreaterThanOrEqual(3);
    }
  });

  it("shows the stretched colour of the figure as the mark beside its switch", () => {
    expect(rgb(color.stretched)).toEqual(ROLE_COLORS.stretched);
    for (const ground of ["surface", "fill"]) {
      expect(contrast(rgb(color.stretched), rgb(color[ground])), `--stretched on --${ground}`).toBeGreaterThanOrEqual(
        3,
      );
    }
  });

  it("draws the legend's ramps and the switches' dots in the figure's colours, framed apart from the panel", () => {
    for (const role of ["drives", "assists", "holds", "stretched"] as const) {
      expect(rgb(color[role]), `--${role}`).toEqual(ROLE_COLORS[role]);
    }
    expect(rgb(color["use-light"])).toEqual(ROLE_LIGHT.drives);
    expect(ROLE_LIGHT.assists).toEqual(ROLE_LIGHT.drives);
    expect(ROLE_LIGHT.holds).toEqual(ROLE_LIGHT.drives);
    expect(rgb(color["stretched-light"])).toEqual(ROLE_LIGHT.stretched);
    for (const ground of ["surface", "fill"]) {
      const line = rgb(color["ramp-line"], rgb(color[ground]));
      expect(contrast(line, rgb(color[ground])), `--ramp-line on --${ground}`).toBeGreaterThanOrEqual(3);
    }
  });

  it.each(["axis-x", "axis-y", "axis-z"])(
    "shows --%s on every backdrop, its letter on it, and as no other mark",
    (axis) => {
      const { top, glow, lit } = TONES[theme];
      const behind = [STAGE[theme], top, glow, lit].map((hex) => `#${hex.toString(16).padStart(6, "0")}`);
      for (const name of [axis, `${axis}-far`]) {
        for (const ground of [...behind, color.surface]) {
          expect(contrast(rgb(color[name]), rgb(ground)), `--${name} on ${ground}`).toBeGreaterThanOrEqual(3);
        }
        expect(contrast(rgb(color["on-ink"]), rgb(color[name])), `the letter on --${name}`).toBeGreaterThanOrEqual(4.5);
        for (const [vision, seen] of Object.entries(VISION)) {
          for (const mark of ["accent", "stretched"]) {
            expect(distance(color[name], color[mark], seen), `--${name} and --${mark}, ${vision}`).toBeGreaterThan(0.1);
          }
        }
      }
    },
  );

  it.each(Object.entries(VISION))("tells the three axes from each other by their tones with %s", (_, vision) => {
    for (const [a, b] of [
      ["x", "y"],
      ["x", "z"],
      ["y", "z"],
    ])
      expect(distance(color[`axis-${a}`], color[`axis-${b}`], vision), `${a} and ${b}`).toBeGreaterThan(0.1);
  });

  it("paints the stage in the colour the page has around it", () => {
    expect(parseInt(color.stage.slice(1), 16)).toBe(STAGE[theme]);
  });

  it("draws the centre of mass in the ink of the theme, haloed in paper", () => {
    const hex = (name: string) => rgb(color[name]).reduce((n, c) => n * 256 + c, 0);
    expect(INK[theme]).toBe(hex("ink"));
    expect(PAPER[theme]).toBe(hex(theme === "light" ? "surface" : "stage"));
    expect(contrast(rgb(color.ink), rgb(color.stage)), "ink on the stage").toBeGreaterThanOrEqual(7);
    expect(
      contrast(rgb(color.ink), rgb(color[theme === "light" ? "surface" : "stage"])),
      "ink on paper",
    ).toBeGreaterThanOrEqual(7);
  });
});
