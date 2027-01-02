import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { built, meta } from "./built";
import { type Held, Holds, toTarget } from "./holds";
import { type Rows, steps } from "./limbs";
import type { Meta, Vec3 } from "./meta";
import { Rig } from "./rig";

describe("the steps of a limb", () => {
  const free = () => [[-180], [180]];
  const none = () => [0];

  it("end at the angle asked for", () => {
    const rows = ([a]: number[]): Rows => ({ residual: [THREE.MathUtils.degToRad(a - 30)], jacobian: [[1]] });
    expect(steps(rows, [0], none, free, () => {}).theta[0]).toBeCloseTo(30, 6);
  });

  it.each([
    ["away from it", 1],
    ["to no number at all", NaN],
  ])("stay where they are if each of them leads %s", (_, slope) => {
    const rows = ([a]: number[]): Rows => ({ residual: [1 + slope * Math.abs(a)], jacobian: [[0.5]] });
    expect(steps(rows, [0], none, free, () => {}).theta).toEqual([0]);
  });
});

describe.each([
  ["male", meta],
  ["female", built("unreleased/dist-female/human-muscle-rig.female.json") as Meta | null],
])("a limb of the %s figure that is held", (_, meta) => {
  if (!meta) return it.skip("needs the built model", () => {});
  const rig = new Rig(meta);
  const holds = new Holds(meta, rig, () => {
    throw new Error("no skin is asked for");
  });
  const q = rig.solve({});
  const root: Vec3 = [0, 0, 0];
  const world = rig.world(q, root);
  const anchor = (name: string) => holds.anchors.get(name)!;
  const at = (name: string) => holds.at(anchor(name), world);
  const held = (name: string, point: THREE.Vector3): Held => ({
    anchor: anchor(name),
    target: toTarget("point", point),
  });
  const bend = (joint: string, fixed: Held[]) => holds.limbs.bend(q, root, holds.limbs.legs([joint], fixed, world));
  const within = (turns: THREE.Quaternion[], joint: string) =>
    Object.entries(rig.decompose(rig.index.get(joint)!, turns[rig.index.get(joint)!])).every(([name, angle]) => {
      const [low, high] = rig.limit(rig.index.get(joint)!, name);
      return angle > low - 1e-3 && angle < high + 1e-3;
    });

  it("reaches with one hand, and with a leg by heel and ball together", () => {
    const can = (joint: string, ...names: string[]) => holds.limbs.canReach(joint, names.map(anchor));
    expect([can("upper_arm_r", "palm_r"), can("upper_arm_r", "palm_l"), can("upper_arm_r")]).toEqual([
      true,
      false,
      false,
    ]);
    expect([can("thigh_r", "heel_r", "ball_r"), can("thigh_r", "heel_r")]).toEqual([true, false]);
  });

  it("brings the hand there and turns no other joint", () => {
    const palm = at("palm_r");
    const point = palm.clone().add(new THREE.Vector3(0.02, 0.12, 0.08));
    const { rotations, missed } = bend("upper_arm_r", [held("palm_r", point)]);
    expect(missed[0][1].metres).toBeLessThan(1e-5);
    expect(holds.at(anchor("palm_r"), rig.world(rotations, root)).distanceTo(point)).toBeLessThan(1e-5);
    for (const name of ["spine_03", "upper_arm_l", "thigh_r"])
      expect(rotations[rig.index.get(name)!].angleTo(q[rig.index.get(name)!])).toBe(0);
  });

  it.each([
    ["two metres away", new THREE.Vector3(0.3, 2, 0.5)],
    ["in the middle of its own shoulder", new THREE.Vector3()],
  ])("is refused by name where its place is %s, and ends in numbers within its limits", (_, off) => {
    const point = world.position[rig.index.get("upper_arm_r")!].clone().add(off);
    const placed = bend("upper_arm_r", [held("palm_r", point)]);
    expect(placed.missed[0][1].metres).toBeGreaterThan(0.005);
    expect(placed.rotations.flatMap((turn) => turn.toArray()).every(Number.isFinite)).toBe(true);
    expect(within(placed.rotations, "forearm_r")).toBe(true);
    expect(() => holds.limbs.check(placed)).toThrow(/^upper_arm_r cannot reach: palm_r ends [\d.]+ mm off its target/);
  });

  it("bends a knee that is a little bent further as the sole comes nearer, and keeps the sole as it is", () => {
    const bent = rig.solve({ thigh_r: { flexion: 20 }, shin_r: { flexion: 40 }, foot_r: { dorsiflexion: 20 } });
    const stood = rig.world(bent, root);
    const fixed = ["heel_r", "ball_r"].map((name) =>
      held(name, holds.at(anchor(name), stood).add(new THREE.Vector3(0, 0.03, 0))),
    );
    const { rotations, missed } = holds.limbs.bend(bent, root, holds.limbs.legs(["thigh_r"], fixed, stood));
    expect([missed[0][1].metres < 1e-5, missed[0][1].degrees < 0.01]).toEqual([true, true]);
    const { flexion } = rig.decompose(rig.index.get("shin_r")!, rotations[rig.index.get("shin_r")!]);
    expect(flexion).toBeGreaterThan(45);
    expect(within(rotations, "shin_r")).toBe(true);
  });
});
