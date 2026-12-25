import { describe, expect, it } from "vitest";
import { built, meta, shipped } from "./built";
import { type Breach, Together } from "./limits";
import type { Meta, PortsFile } from "./meta";
import { type Angles, Rig } from "./rig";
import { copyAngles } from "./solver";

// The cases that the pipeline's tests answer as well (tests/test_limits.py), and its answers for the poses of the
// reference data (ADR 18). The tests skip without the built files.
interface Case {
  name: string;
  angles: Angles;
}
const cases: {
  allowed: Case[];
  refused: (Case & { by: string[] })[];
  room: (Case & { joint: string; rotation: string; low: [number, number]; high: [number, number] })[];
} = built("tests/data/joint_rules.json");
const bodies: [string, Meta | null][] = [
  ["male", meta],
  ["female", built("unreleased/dist-female/human-muscle-rig.female.json")],
];
/** A breach as the cases name it: a rule, or the two shapes. */
const named = ({ rule, of }: Breach) => (rule === "contact" ? [rule, ...of].join(" ") : rule);

for (const [body, meta] of bodies) {
  describe.skipIf(!meta?.jointRules)(`what the ${body} body can take`, () => {
    if (!meta?.jointRules) return;
    const rig = new Rig(meta);
    const together = new Together(rig, meta);

    it.each(cases.allowed)("allows $name", ({ angles }) => {
      expect(together.outside(angles)).toEqual([]);
    });

    it.each(cases.refused)("refuses $name", ({ angles, by }) => {
      expect(together.outside(angles).map(named)).toEqual(expect.arrayContaining(by));
    });

    it.each(cases.room)("bounds the $name", ({ angles, joint, rotation, low, high }) => {
      const [first, last] = together.room(joint, rotation, angles);
      expect(first).toBeGreaterThanOrEqual(low[0] - 0.01);
      expect(first).toBeLessThanOrEqual(low[1] + 0.01);
      expect(last).toBeGreaterThanOrEqual(high[0] - 0.01);
      expect(last).toBeLessThanOrEqual(high[1] + 0.01);
    });

    it("leaves a pose inside as it is and stops one on its way outside where the limit lies", () => {
      const start = { thigh_r: { flexion: 100 } };
      const inside = { thigh_r: { flexion: 130 }, shin_r: { flexion: 5 } };
      expect(together.toward(start, inside)).toBe(inside);
      const { thigh_r } = together.toward(start, { thigh_r: { flexion: 150 } }); // the knee straight: 140
      expect(thigh_r.flexion).toBeGreaterThan(139.9);
      expect(thigh_r.flexion).toBeLessThanOrEqual(140 + 1e-6);
    });

    it("turns the arm out as it is raised to the side, and only as far as it has to", () => {
      const start = { upper_arm_r: { abduction: 100 } };
      const raised = together.yielded(start, { upper_arm_r: { abduction: 165 } }, [
        { joint: "upper_arm_r", dof: "rotation" },
      ]);
      expect(together.outside(raised)).toEqual([]);
      expect(raised.upper_arm_r.abduction).toBe(165);
      expect(raised.upper_arm_r.rotation).toBeGreaterThan(10);
      expect(raised.upper_arm_r.rotation).toBeLessThan(60);
      const less = copyAngles(raised);
      less.upper_arm_r.rotation -= 2;
      expect(together.outside(less).map((b) => b.rule)).toContain("arm_turn");
    });

    it("turns a raised arm by itself so that it stays inside what is easy, alike on both sides", () => {
      const turned = (arm: string, dof: string, value: number) =>
        together.turnAlong(arm, {}, {}, { [arm]: { [dof]: value } });
      const raised: [string, number[]][] = [
        ["flexion", [-90, 30, 90, 135, 180]],
        ["abduction", [60, 90, 130, 165]],
      ];
      for (const [dof, values] of raised) {
        for (const value of values) {
          const rotation = turned("upper_arm_r", dof, value);
          expect(turned("upper_arm_l", dof, value)).toBe(rotation);
          const past = together.outside({ upper_arm_r: { [dof]: value, rotation } }, "easy").map((b) => b.rule);
          expect(past, `${dof} ${value}`).not.toContain("arm_turn");
        }
      }
      expect(turned("upper_arm_r", "abduction", 90)).toBe(0); // no more than it has to
    });

    it("lets a forearm slide along the body and never go deeper into it", () => {
      const start = { upper_arm_r: { flexion: 20, abduction: 5, rotation: -20 }, forearm_r: { flexion: 80 } };
      const yielding = ["flexion", "abduction"].map((dof) => ({ joint: "upper_arm_r", dof }));
      expect(together.outside(start)).toEqual([]);
      const pressed = copyAngles(start);
      pressed.upper_arm_r.abduction = -20; // the forearm into the belly
      expect(together.outside(pressed).some((b) => b.rule === "contact")).toBe(true);
      const slid = together.yielded(start, pressed, yielding);
      expect(together.outside(slid)).toEqual([]);
      expect(slid).not.toEqual(start);
    });

    it("lets a pose that lies outside only come back", () => {
      const angles = { thigh_l: { flexion: -45 } }; // the hip alone goes back 30
      expect(together.outside(angles)).toEqual([
        { rule: "hip_extension", of: ["thigh_l.flexion"], by: expect.closeTo(15) },
      ]);
      expect(together.room("thigh_l", "flexion", angles)[0]).toBe(-45);
      const farther = together.toward(angles, { thigh_l: { flexion: -50 } });
      expect(farther.thigh_l.flexion).toBeCloseTo(-45, 3);
      const nearer = { thigh_l: { flexion: -35 } };
      expect(together.toward(angles, nearer)).toBe(nearer);
    });
  });
}

const ports: PortsFile | null = shipped(meta?.files.ports);

describe.skipIf(!ports?.limits)("the pipeline's answers for the poses of the reference data", () => {
  if (!meta || !ports?.limits) return;
  const together = new Together(new Rig(meta), meta);

  it.each(Object.keys(ports.limits.poses))("%s lies outside of the same, by as much", (name) => {
    for (const level of ["limit", "easy"] as const) {
      const given = ports.limits!.poses[name][level] ?? [];
      if (level === "easy" && !given.length) continue; // the file says it of some poses
      const found = together.outside(ports.poses[name].angles, level);
      const strong = (breaches: Breach[]) => breaches.filter((b) => b.by > 1e-4).map((b) => [b.rule, ...b.of]);
      expect(strong(found)).toEqual(strong(given));
      for (const b of given) {
        const own = found.find((f) => f.rule === b.rule && f.of.join() === b.of.join());
        expect(Math.abs((own?.by ?? 0) - b.by)).toBeLessThan(b.rule === "contact" ? 1e-5 : 0.01);
      }
    }
  });

  it.each(ports.limits.room)("$pose leaves $joint $rotation the same room", (given) => {
    for (const level of ["limit", "easy"] as const) {
      const [low, high] = together.room(given.joint, given.rotation, ports.poses[given.pose].angles, level);
      expect(Math.abs(low - given[level][0])).toBeLessThan(0.01);
      expect(Math.abs(high - given[level][1])).toBeLessThan(0.01);
    }
  });
});
