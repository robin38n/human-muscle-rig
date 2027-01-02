import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { PropSpec } from "./meta";
import { Materials, propsOf } from "./props";
import { frameOf, hanging, held, placeRings, ringGrip, ringHold, ringsOf, ringTargets } from "./rings";

const RING: PropSpec = { id: "ring_r", kind: "ring", at: [-0.25, 3, 0], strap: 0.5, radius: 0.104, tube: 0.014 };
const v = (a: number[]) => new THREE.Vector3(...a);

describe("rings (pipeline/props.py Prop.grip and Prop.held)", () => {
  it("holds a hand where the strap is taut: plumb, swung and leaning", () => {
    expect(ringGrip(RING)).toEqual([-0.25, 3 - 0.5 - 0.208, 0].map((x) => expect.closeTo(x, 12)));
    for (const [swing, tilt] of [
      [[0.04, 0], 20],
      [[-0.1, 0.1], -30],
    ] as [[number, number], number][]) {
      const grip = v(ringGrip(RING, swing, tilt));
      const parts = held(RING, grip, v([0, 0, 1]), v([-1, 0, 0]), tilt);
      expect(parts.length).toBeCloseTo(RING.strap, 12);
      expect(parts.strap.stretch).toBeCloseTo(1, 12);
      const centre = parts.ring.position.clone().add(v(RING.at));
      expect(centre.distanceTo(grip)).toBeCloseTo(RING.radius, 12);
    }
    expect(() => ringGrip(RING, [0.8, 0])).toThrow(/swung up to its strap's top/);
    expect(() => ringGrip(RING, [0, 0], 90)).toThrow(/leans less than 90 degrees/);
  });

  it("moves a ring held at another place or tilt between the keys, on the sphere its taut strap holds it on", () => {
    const from = { kind: "point" as const, prop: "ring_r", point: ringGrip(RING, [0.04, 0], 20), tilt: 20 };
    const to = { kind: "point" as const, prop: "ring_r", point: ringGrip(RING, [-0.06, 0.02], 30), tilt: 30, from: 0 };
    const holds = [
      { time: 0, hold: { palm_r: from } },
      { time: 0.5, hold: { palm_r: to } },
    ];
    for (let f = 0; f <= 15; f++) {
      const moved = ringTargets(holds, [RING], f).palm_r as typeof from;
      const s = f / 15;
      expect(moved.tilt).toBeCloseTo(20 + 10 * s * s * (3 - 2 * s), 9);
      const phi = (moved.tilt * Math.PI) / 180;
      const reach = 2 * 0.104 * Math.cos(phi) + Math.sqrt(0.25 - (2 * 0.104 * Math.sin(phi)) ** 2);
      expect(v(moved.point).distanceTo(v(RING.at))).toBeCloseTo(reach, 12);
    }
    expect(ringHold(holds, [RING], 0.5)!.palm_r).toEqual({
      ...to,
      from: undefined,
      point: to.point.map((x) => expect.closeTo(x, 12)),
    });
    expect(ringTargets(holds.slice(0, 1), [RING], 7)).toEqual({});
  });

  it("takes a time half way between two frames for the even one, as the pipeline does", () => {
    expect([0.35, 0.75, 0.85, 1.15, 1.2].map((time) => frameOf(time))).toEqual([10, 22, 26, 34, 36]);
    const plumb = { kind: "point" as const, prop: "ring_r", point: ringGrip(RING), tilt: 0 };
    const leaning = { ...plumb, point: ringGrip(RING, [0, 0], 10), tilt: 10 };
    const holds = [
      { time: 0, hold: { palm_r: plumb } },
      { time: 0.35, hold: { palm_r: leaning } },
    ];
    expect([9, 10].map((frame) => ringHold(holds, [RING], frame / 30)!.palm_r)).toEqual([plumb, leaning]);
  });

  it("puts the ring and the strap of a setup's group where the hand holds them, else hanging", () => {
    const group = propsOf("rings", [RING], new Materials());
    const node = group.getObjectByName("ring_r")!;
    expect(node.position.toArray()).toEqual(RING.at);
    expect(node.getObjectByName("ring")!.position.toArray()).toEqual([0, -0.604, 0].map((x) => expect.closeTo(x, 12)));
    const grip = ringGrip(RING, [0.04, 0], 20);
    const anchors = { palm_r: { joint: "hand_r", offset: [0, 0, 0], region: [], along: [0, 0, 1], back: [-1, 0, 0] } };
    const hold = { palm_r: { kind: "point" as const, prop: "ring_r", point: grip, tilt: 20 } };
    const rings = ringsOf([RING], hold, anchors as never, () => new THREE.Matrix4().makeTranslation(...grip));
    placeRings(group, rings);
    const ring = node.getObjectByName("ring")!;
    expect(ring.position.distanceTo(rings.get("ring_r")!.ring.position)).toBe(0);
    expect(node.getObjectByName("strap")!.scale.y).toBeCloseTo(1, 12);
    placeRings(
      group,
      ringsOf([RING], null, {}, () => new THREE.Matrix4()),
    );
    expect(ring.position.toArray()).toEqual(hanging(RING).ring.position.toArray());
  });
});
