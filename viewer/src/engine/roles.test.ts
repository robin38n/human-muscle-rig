import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { VISION, distance, hex } from "../vision";
import { HIGHLIGHT } from "./palette";
import { ROLES, ROLE_COLORS, ROLE_LIGHT, atWorkRamp, intensities, roleColor, roleColors } from "./roles";

const MUSCLE = "#96989e"; // the muscles' default colour (layers[].defaultColor)
const PALE = { bone: "#e8e2cd", tendon: "#d6dbe4" }; // the other layers' defaults
const STEPS = Array.from({ length: 21 }, (_, i) => i / 20); // intensities from 0 to 1
const ACTIVATION = ROLES.filter((r) => r !== "stretched");
// the pipeline's shots (run it first); the test of their colours skips without them
const shotsFile = new URL("../../../build/verify/shots.json", import.meta.url);
const shots: { roleColors: Record<string, unknown> } | null = existsSync(shotsFile)
  ? JSON.parse(readFileSync(shotsFile, "utf8"))
  : null;

/** Relative luminance of an sRGB colour. */
const luminance = (rgb: readonly number[]) =>
  rgb
    .map((c) => c / 255)
    .map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4))
    .reduce((sum, c, i) => sum + c * [0.2126, 0.7152, 0.0722][i], 0);

describe("role colours", () => {
  it.each(Object.entries(VISION))("differ from each other, the highlight and the muscles with %s", (_, vision) => {
    for (const [i, role] of ROLES.entries()) {
      const color = hex(ROLE_COLORS[role]);
      expect(distance(color, hex(HIGHLIGHT), vision), `${role} and the highlight`).toBeGreaterThan(0.1);
      expect(distance(color, MUSCLE, vision), `${role} and the muscles`).toBeGreaterThan(0.1);
      for (const [layer, pale] of Object.entries(PALE)) {
        expect(distance(color, pale, vision), `${role} and ${layer}`).toBeGreaterThan(0.08);
      }
      for (const other of ROLES.slice(i + 1)) {
        expect(distance(color, hex(ROLE_COLORS[other]), vision), `${role} and ${other}`).toBeGreaterThan(0.1);
      }
    }
  });

  // a muscle in use, however lightly, never looks unused, highlighted or like bone and tendon
  it.each(Object.entries(VISION))(
    "stay apart from the highlight, the muscles and the pale layers at every intensity with %s",
    (_, vision) => {
      for (const role of ROLES) {
        for (const t of STEPS) {
          const color = hex(roleColor(role, t));
          expect(distance(color, hex(HIGHLIGHT), vision), `${role} at ${t} and the highlight`).toBeGreaterThan(0.1);
          expect(distance(color, MUSCLE, vision), `${role} at ${t} and the muscles`).toBeGreaterThan(0.1);
          for (const [layer, pale] of Object.entries(PALE)) {
            expect(distance(color, pale, vision), `${role} at ${t} and ${layer}`).toBeGreaterThan(0.08);
          }
        }
      }
    },
  );

  it.each(Object.entries(VISION))(
    "keep stretched apart from the activation at any intensities with %s",
    (_, vision) => {
      for (const role of ACTIVATION) {
        for (const t of STEPS) {
          for (const u of STEPS) {
            const d = distance(hex(roleColor(role, t)), hex(roleColor("stretched", u)), vision);
            expect(d, `${role} at ${t}, stretched at ${u}`).toBeGreaterThan(0.1);
          }
        }
      }
    },
  );

  it("run from light to dark, and at the same intensity a stronger role is darker", () => {
    for (const role of ROLES) {
      expect(roleColor(role, 0)).toEqual(ROLE_LIGHT[role]);
      expect(roleColor(role)).toEqual(ROLE_COLORS[role]);
      expect(luminance(ROLE_LIGHT[role])).toBeGreaterThan(luminance(ROLE_COLORS[role]));
    }
    for (const t of STEPS.slice(1)) {
      const [drives, assists, holds] = ACTIVATION.map((role) => luminance(roleColor(role, t)));
      expect(drives, `drives at ${t}`).toBeLessThan(assists);
      expect(assists, `assists at ${t}`).toBeLessThan(holds);
    }
    // the intensity shows: the two ends of every ramp are apart
    for (const role of ROLES)
      expect(distance(hex(ROLE_LIGHT[role]), hex(ROLE_COLORS[role]), VISION.full)).toBeGreaterThan(0.05);
  });

  // the work of one moment: a muscle at rest looks at rest, and each lights up in the colour of its role
  it("run from the grey of the muscles to the full colour where they show the work of a moment", () => {
    const strength = (rgb: readonly number[]) => Math.max(...rgb) - Math.min(...rgb);
    for (const role of ACTIVATION) {
      expect(distance(hex(roleColor(role, 0, true)), MUSCLE, VISION.full), `${role} at rest`).toBeLessThan(0.1);
      expect(roleColor(role, 1, true)).toEqual(ROLE_COLORS[role]);
      const strengths = STEPS.map((t) => strength(roleColor(role, t, true)));
      expect(strengths, role).toEqual([...strengths].sort((a, b) => a - b));
    }
    expect(roleColor("stretched", 0.4, true)).toEqual(roleColor("stretched", 0.4));
    expect(roleColor("assists", 0.75, true)).toEqual(ROLE_COLORS.assists); // as hard as one that assists works
    expect(atWorkRamp("holds")).toMatch(
      /^linear-gradient\(to right, rgb\(170 171 160\) 0%, .* rgb\(250 245 40\) 100%\)$/,
    );
  });

  it.each(Object.entries(VISION))(
    "show the work of a moment apart from the highlight and the stretch with %s",
    (_, vision) => {
      for (const role of ACTIVATION) {
        for (const t of STEPS) {
          const color = hex(roleColor(role, t, true));
          expect(distance(color, hex(HIGHLIGHT), vision), `${role} at ${t} and the highlight`).toBeGreaterThan(0.1);
          for (const u of STEPS) {
            const d = distance(color, hex(roleColor("stretched", u)), vision);
            expect(d, `${role} at ${t}, stretched at ${u}`).toBeGreaterThan(0.1);
          }
        }
      }
    },
  );

  it("paints a structure with several roles in the first of them, at its intensity", () => {
    const colors = roleColors({ stretched: [5, 6], holds: new Map([[6, 0.5]]), drives: [7] });
    expect(colors.get(5)).toEqual(ROLE_COLORS.stretched);
    expect(colors.get(6)).toEqual(roleColor("holds", 0.5));
    expect(colors.get(7)).toEqual(ROLE_COLORS.drives);
    expect(colors.has(8)).toBe(false);
  });

  // the other renderers of the verification shots take them from there (rig/shots.yaml)
  it.skipIf(!shots)("are the colours of the verification shots", () => {
    for (const role of ROLES)
      expect(shots!.roleColors[role], role).toEqual({ light: ROLE_LIGHT[role], full: ROLE_COLORS[role] });
  });

  it("takes cells as a list at intensity 1 or with their intensities", () => {
    expect(intensities([3, 4])).toEqual(
      new Map([
        [3, 1],
        [4, 1],
      ]),
    );
    expect(intensities(new Map([[3, 0.2]]))).toEqual(new Map([[3, 0.2]]));
    expect(intensities(undefined).size).toBe(0);
    expect(roleColor("drives", 0.5)).toEqual([248, 176, 68]); // half way, rounded
  });
});
