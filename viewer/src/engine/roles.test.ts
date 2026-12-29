import { describe, expect, it } from "vitest";
import { VISION, distance, hex, luminance } from "../vision";
import { built } from "./built";
import { HIGHLIGHT } from "./palette";
import {
  LEAST_WORK,
  ROLES,
  ROLE_COLORS,
  ROLE_LIGHT,
  atWorkRamp,
  intensities,
  roleColor,
  roleColors,
  workColor,
  workRamp,
} from "./roles";

const MUSCLE = "#96989e"; // the muscles' default colour (layers[].defaultColor)
const PALE = { bone: "#e8e2cd", tendon: "#d6dbe4" }; // the other layers' defaults
const STEPS = Array.from({ length: 21 }, (_, i) => i / 20); // intensities from 0 to 1
const ACTIVATION = ROLES.filter((r) => r !== "stretched");
// the pipeline's shots (run it first); the test of their colours skips without them
const shots: { roleColors: Record<string, unknown> } | null = built("build/verify/shots.json");

describe("role colours", () => {
  it.each(Object.entries(VISION))("differ from each other with %s", (_, vision) => {
    for (const [i, role] of ROLES.entries()) {
      const color = hex(ROLE_COLORS[role]);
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

describe("the colours of the work that is worked out", () => {
  it("run from the grey of the muscles to the full colour of one that drives", () => {
    expect(hex(workColor(LEAST_WORK))).toBe(MUSCLE);
    expect(workColor(0)).toEqual(workColor(LEAST_WORK));
    expect([workColor(1), workColor(2.4)]).toEqual([ROLE_COLORS.drives, ROLE_COLORS.drives]);
    const warmth = STEPS.map((t) => workColor(t)[0] - workColor(t)[2]);
    expect(warmth).toEqual([...warmth].sort((a, b) => a - b));
    expect(workRamp()).toMatch(/^linear-gradient\(to right, rgb\(150 152 158\) 4%, .* rgb\(240 100 0\) 100%\)$/);
  });

  // an ordinary movement takes a third of what a muscle can do: it shows, and twice as much looks like more
  it.each(Object.entries(VISION))("tell little work from none and from much with %s", (_, vision) => {
    const [little, some, much] = [0.1, 0.3, 0.6].map((t) => hex(workColor(t)));
    expect(distance(little, MUSCLE, vision)).toBeGreaterThan(0.05);
    expect(distance(some, little, vision)).toBeGreaterThan(0.05);
    expect(distance(much, some, vision)).toBeGreaterThan(0.05);
  });

  it.each(Object.entries(VISION))("stay apart from the highlight and the stretch with %s", (_, vision) => {
    for (const t of STEPS) {
      const color = hex(workColor(t));
      expect(distance(color, hex(HIGHLIGHT), vision), `${t} and the highlight`).toBeGreaterThan(0.1);
      for (const u of STEPS)
        expect(distance(color, hex(roleColor("stretched", u)), vision), `${t}, stretched at ${u}`).toBeGreaterThan(0.1);
    }
  });
});
