import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { meta } from "./built";
import { GUIDE_LAYER, centreOfMass, createGuide, guideTop, segmentsOf } from "./mass";
import { Rig, fromRotations } from "./rig";

const PIPELINE = {
  rest: [0, 0.873347, 0.079658],
  chin_up_hang: [0, 0.944886, 0.017012],
  plank: [0, 0.166102, 0.881422],
} as const;

describe.skipIf(!meta)("the centre of mass", () => {
  if (!meta) return;
  const m = meta;
  const rig = new Rig(m);
  const segments = segmentsOf(m, rig);
  const worldOf = (name: string) => {
    const { rotations, rootTranslation } = m.poses[name];
    return rig.world(fromRotations(rig, rotations), rootTranslation);
  };

  it("is the pipeline's, for the rest pose and two posed examples", () => {
    for (const [name, expected] of Object.entries(PIPELINE)) {
      const c = centreOfMass(segments, worldOf(name));
      const root = m.poses[name].rootTranslation;
      expect(c.toArray(), name).toEqual(expected.map((v, i) => expect.closeTo(v + root[i], 3)));
    }
  });

  it("weighs the sixteen segments of the metadata, whose shares make one", () => {
    expect(segments).toHaveLength(16);
    expect(segments.reduce((sum, s) => sum + s.share, 0)).toBeCloseTo(1, 5);
    expect(centreOfMass([], worldOf("rest")).toArray()).toEqual([0, 0, 0]);
  });

  it("puts the line's end over the highest joint", () => {
    const world = worldOf("chin_up_hang");
    const hands = Math.max(...world.position.map((p) => p.y));
    expect(guideTop(world)).toBeGreaterThan(hands + 0.1);
    expect(guideTop(world)).toBeGreaterThan(centreOfMass(segments, world).y);
  });

  it("places the hanging body directly under the bar", () => {
    const world = worldOf("chin_up_hang");
    const bar = m.setups[m.poses.chin_up_hang.setup!].props!.find((p) => p.id === "bar")!;
    const centre = centreOfMass(segments, world);
    expect(centre.y).toBeLessThan(bar.at[1]);
    expect(centre.z).toBeCloseTo(bar.at[2], 5);
  });
});

describe("the guide", () => {
  it("is a mark, a foot, and a line with a halo, on a layer that picking does not see", () => {
    const { group } = createGuide();
    expect(group.children.map((c) => c.name).sort()).toEqual(["foot", "halo", "line", "mark"]);
    const picking = new THREE.PerspectiveCamera();
    const drawing = new THREE.PerspectiveCamera();
    drawing.layers.enable(GUIDE_LAYER);
    for (const part of group.children) {
      expect(part.layers.test(picking.layers), part.name).toBe(false);
      expect(part.layers.test(drawing.layers), part.name).toBe(true);
    }
  });

  it("puts the mark at the centre, the foot and the line's start on the floor under it, and the line up to its end", () => {
    const guide = createGuide();
    guide.place(new THREE.Vector3(0.1, 1.2, -0.3), 2.1);
    const at = (name: string) => guide.group.getObjectByName(name)!;
    expect(at("mark").position.toArray()).toEqual([0.1, 1.2, -0.3]);
    expect(at("foot").position.toArray()).toEqual([0.1, 0, -0.3]);
    for (const name of ["line", "halo"]) {
      expect(at(name).position.toArray()).toEqual([0.1, 0, -0.3]);
      expect(at(name).scale.y).toBe(2.1);
    }
  });

  it("takes the ink and the paper of the theme, and lets go of what it holds", () => {
    const guide = createGuide();
    const line = guide.group.getObjectByName("line") as THREE.Mesh & { material: { color: THREE.Color } };
    guide.setTheme("light");
    const light = line.material.color.getHex();
    guide.setTheme("dark");
    expect(line.material.color.getHex()).not.toBe(light);
    expect(() => guide.dispose()).not.toThrow();
  });
});
