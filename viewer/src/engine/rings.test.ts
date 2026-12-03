import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { PropSpec } from "./meta";
import { propsOf } from "./model";
import { hanging, held, placeRings, ringGrip, ringsOf } from "./rings";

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
      expect(parts.length).toBeCloseTo(RING.strap!, 12); // the strap neither stretches nor sags
      expect(parts.strap.stretch).toBeCloseTo(1, 12);
      const centre = parts.ring.position.clone().add(v(RING.at));
      expect(centre.distanceTo(grip)).toBeCloseTo(RING.radius!, 12);
    }
    expect(() => ringGrip(RING, [0.8, 0])).toThrow(/swung up to its strap's top/);
    expect(() => ringGrip(RING, [0, 0], 90)).toThrow(/leans less than 90 degrees/);
  });

  it("puts the ring and the strap of a setup's group where the hand holds them, else hanging", () => {
    const group = propsOf("rings", [RING]);
    const node = group.getObjectByName("ring_r")!;
    expect(node.position.toArray()).toEqual(RING.at);
    expect(node.getObjectByName("ring")!.position.toArray()).toEqual([0, -0.604, 0].map((x) => expect.closeTo(x, 12)));
    const grip = ringGrip(RING, [0.04, 0], 20);
    // a hand whose joint sits at the grip, turned as in the rest pose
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
