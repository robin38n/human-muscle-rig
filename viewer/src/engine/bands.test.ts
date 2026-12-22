import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { bandsOf, placeBands, stretched } from "./bands";
import type { PropSpec } from "./meta";
import { Materials, propsOf } from "./props";
import { checked } from "./motionfile";

const BAR: PropSpec = { id: "bar", kind: "cylinder", axis: "x", radius: 0.014, length: 1.2, at: [0, 2.3, 0] };
const BAND: PropSpec = {
  id: "band",
  kind: "band",
  at: [-0.08, 2.29, 0.01],
  anchor: "instep_r",
  length: 1,
  longest: 2.5,
  radius: 0.006,
};
const v = (a: number[]) => new THREE.Vector3(...a);

describe("a band (pipeline/props.py Prop.stretched)", () => {
  it("is drawn taut from its at to its end, thinner as it stretches, and hidden slack or past its longest", () => {
    const end = v(BAND.at).add(v([0, -1.2, 1.6]));
    const parts = stretched(BAND, end);
    expect(parts.taut).toBe(true);
    expect(parts.length).toBeCloseTo(2, 12);
    expect(parts.radius).toBeCloseTo(0.006 * Math.sqrt(0.5), 12);
    // the cylinder of height 1 along y, centred: its ends at at and at the end
    const top = v([0, 0.5, 0]).multiply(parts.scale).applyQuaternion(parts.quaternion).add(parts.position);
    expect(top.add(v(BAND.at)).distanceTo(end)).toBeLessThan(1e-12);
    expect(stretched(BAND, v(BAND.at).add(v([0, -0.9, 0]))).taut).toBe(false);
    expect(stretched(BAND, v(BAND.at).add(v([0, -2.6, 0]))).taut).toBe(false);
  });

  it("puts the strand of a setup's group at its anchor's point, hidden where it is not taut", () => {
    const group = propsOf("tied", [BAR, BAND], new Materials());
    const strand = group.getObjectByName("band")!.children[0]; // the node "band" of the band named so
    expect(strand.visible).toBe(false); // nothing to draw until the figure is shown
    const anchors = { instep_r: { joint: "foot_r", offset: [0, 0, 0.1], region: [] } };
    const world = () => new THREE.Matrix4().makeTranslation(-0.08, 1.2, 0.8);
    const bands = bandsOf([BAR, BAND], anchors as never, world);
    expect([...bands.keys()]).toEqual(["band"]);
    expect(bands.get("band")!.end.toArray()).toEqual([-0.08, 1.2, 0.9].map((x) => expect.closeTo(x, 12)));
    placeBands(group, bands);
    expect(strand.visible).toBe(true);
    expect(strand.scale.y).toBeCloseTo(bands.get("band")!.length, 12);
    placeBands(
      group,
      bandsOf([BAR, BAND], anchors as never, () => new THREE.Matrix4().makeTranslation(-0.08, 2, 0)),
    );
    expect(strand.visible).toBe(false); // slack
  });

  it("is refused in a motion file where it cannot be", () => {
    const file = (band: Partial<PropSpec>) => ({ setups: { tied: { props: [BAR, { ...BAND, ...band }] } } });
    expect(() => checked(file({}))).not.toThrow();
    expect(() => checked(file({ longest: 1 }))).toThrow(/a band stretches \(longest > length\)/);
    expect(() => checked(file({ at: [-0.08, 2, 0.3] }))).toThrow(/band band is tied to a box, a cylinder or the floor/);
    expect(() => checked(file({ at: [0.3, 0.004, 0.2] }))).not.toThrow(); // on the floor
    expect(() => checked(file({ anchor: undefined }))).toThrow(/anchor/);
  });
});
