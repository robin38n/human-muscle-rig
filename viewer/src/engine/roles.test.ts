import { describe, expect, it } from "vitest";
import { VISION, distance, hex } from "../vision";
import { HIGHLIGHT } from "./palette";
import { ROLES, ROLE_COLORS, roleColors } from "./roles";

const MUSCLE = "#96989e"; // the muscles' default colour (layers[].defaultColor)
const PALE = { bone: "#e8e2cd", tendon: "#d6dbe4" }; // the other layers' defaults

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

  it("paints a structure with several roles in the first of them", () => {
    const colors = roleColors({ stretched: [5, 6], holds: [6], drives: [7] });
    expect(colors.get(5)).toEqual(ROLE_COLORS.stretched);
    expect(colors.get(6)).toEqual(ROLE_COLORS.holds);
    expect(colors.get(7)).toEqual(ROLE_COLORS.drives);
    expect(colors.has(8)).toBe(false);
  });
});
