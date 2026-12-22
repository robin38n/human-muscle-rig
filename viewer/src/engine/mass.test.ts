import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { GUIDE_LAYER, centreOfMass, createGuide, guideTop, segmentsOf } from "./mass";
import type { Meta } from "./meta";
import { Rig, fromRotations } from "./rig";

const path = new URL("../../../unreleased/dist/human-muscle-rig.json", import.meta.url);
const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

// Metres from pipeline.balance.Mass(skeleton).centre(pose.world_matrices(skeleton, q)) using the placed rotations.
// Add the file's translation separately so a refitted grip or floor contact can move the figure as a whole.
const PIPELINE = {
  rest: [0, 0.873519, 0.079438],
  chin_up_hang: [0, 0.933391, 0.081893],
  plank: [0, 0.16506, 0.885383],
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
    expect(centreOfMass([], worldOf("rest")).toArray()).toEqual([0, 0, 0]); // no masses: nothing to show
  });

  it("puts the line's end over the highest joint", () => {
    const world = worldOf("chin_up_hang");
    const hands = Math.max(...world.position.map((p) => p.y));
    expect(guideTop(world)).toBeGreaterThan(hands + 0.1);
    expect(guideTop(world)).toBeGreaterThan(centreOfMass(segments, world).y);
  });
});

describe("the guide", () => {
  it("is a mark, a foot, and a line with a halo, on a layer that picking does not see", () => {
    const { group } = createGuide();
    expect(group.children.map((c) => c.name).sort()).toEqual(["foot", "halo", "line", "mark"]);
    const picking = new THREE.PerspectiveCamera(); // sees the first layer only, as the view's camera does between frames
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
      expect(at(name).scale.y).toBe(2.1); // the unit line stretched up to the end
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
