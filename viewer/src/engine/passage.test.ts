import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { meta } from "../state/harness";
import type { Pose, Vec3 } from "./meta";
import { Outline } from "./outline";
import { Passage, type Posed } from "./passage";
import { Rig, fromRotations } from "./rig";

describe.skipIf(!meta)("the way of a figure from one pose to another", () => {
  if (!meta) return;
  const rig = new Rig(meta);
  const outline = Outline.bare(meta);
  const walker = { rig, lowest: (world: ReturnType<Rig["world"]>) => outline.lowest(world) };
  const posed = ({ rotations, rootTranslation }: Pose): Posed => ({ turns: fromRotations(rig, rotations), root: rootTranslation }); // prettier-ignore
  const pose = (name: string) => posed(meta!.poses[name]);
  const at = ({ turns, root }: Posed) => rig.world(turns, root).position;
  const apart = (a: Posed, b: Posed) => {
    const there = at(b);
    return Math.max(...at(a).map((p, j) => p.distanceTo(there[j])));
  };
  const hips = (p: Posed) => at(p)[rig.index.get("pelvis")!];

  const PAIRS = [
    ["stand", "handstand"],
    ["stand", "supine_rest"],
    ["supine_rest", "plank"],
    ["plank", "stand"],
    ["squat_bottom", "human_flag"],
    ["front_split", "ring_support"],
    ["handstand", "pancake"],
    ["planche", "squat_stand"],
  ];

  it.each(PAIRS)("starts at %s and ends at %s, with no jump in between and never through the floor", (a, b) => {
    const [from, to] = [pose(a), pose(b)];
    const way = new Passage(walker, from, to);
    expect(way.seconds).toBeGreaterThan(0.36);
    expect(way.seconds).toBeLessThanOrEqual(0.95);
    expect(apart(way.at(0, to), from)).toBeLessThan(1e-6);
    expect(apart(way.at(way.seconds - 1e-4, to), to)).toBeLessThan(1e-3);
    expect(way.at(way.seconds, to)).toBe(to);
    const least = Math.min(0, ...[from, to].map(({ turns, root }) => outline.lowest(rig.world(turns, root))));
    const steps = Array.from({ length: 61 }, (_, i) => way.at((i / 60) * way.seconds, to));
    const far = apart(from, to);
    steps.forEach((step, i) => {
      if (i) expect(apart(steps[i - 1], step), `step ${i}`).toBeLessThan(0.12 * (far + 1));
      expect(outline.lowest(rig.world(step.turns, step.root)), `step ${i}`).toBeGreaterThan(least - 0.007);
    });
  });

  it("turns the joints between others by their rule all the way", () => {
    const [from, to] = [pose("stand"), pose("deep_lunge")];
    const { turns } = new Passage(walker, from, to).at(0.2, to);
    const ruled = rig.settled(turns.map((q) => q.clone()));
    turns.forEach((q, j) => expect(q.angleTo(ruled[j]), rig.joints[j].name).toBeLessThan(1e-6));
  });

  it("turns a joint with one axis through its range, also where the other way round is shorter", () => {
    const joint = rig.index.get("radius_r")!;
    const turned = (supination: number): Posed => ({ turns: rig.solve({ radius_r: { supination } }), root: [0, 0, 0] });
    for (const [down, up] of [
      [-175, 10],
      [-170, 10],
    ]) {
      for (const [from, to] of [
        [turned(down), turned(up)],
        [turned(up), turned(down)],
      ]) {
        const way = new Passage(walker, from, to);
        const angles = [0.2, 0.5, 0.8].map((share) => {
          return rig.decompose(joint, way.at(share * way.seconds, to).turns[joint]).supination;
        });
        expect(Math.abs(angles[1] - (down + up) / 2)).toBeLessThan(1);
        expect(Math.max(...angles)).toBeLessThan(up);
        expect(Math.min(...angles)).toBeGreaterThan(down);
      }
    }
  });

  it("goes a longer way in a longer time, or in the time it is given", () => {
    const seconds = (a: string, b: string) => new Passage(walker, pose(a), pose(b)).seconds;
    expect(seconds("stand", "arms_overhead")).toBeLessThan(seconds("stand", "handstand"));
    expect(new Passage(walker, pose("stand"), pose("plank"), { seconds: 0.2 }).seconds).toBe(0.2);
  });

  it("takes a body over its feet to the ground, and round its hips into a handstand", () => {
    const [stand, lying, upside] = [pose("stand"), pose("supine_rest"), pose("handstand")];
    const down = new Passage(walker, stand, lying);
    const half = hips(down.at(down.seconds / 2, lying));
    const [a, b] = [hips(stand), hips(lying)];
    expect(half.y).toBeGreaterThan((a.y + b.y) / 2);
    const over = new Passage(walker, stand, upside);
    const middle = hips(over.at(over.seconds / 2, upside));
    expect(middle.distanceTo(hips(stand).lerp(hips(upside), 0.5))).toBeLessThan(0.15);
  });

  it("goes over forwards where both ways are as far", () => {
    const stand = pose("stand");
    const over = { turns: stand.turns.map((q) => q.clone()), root: [0, 1.9, 0] as Vec3 };
    over.turns[0].setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI);
    for (const slightly of [-0.01, 0.01]) {
      const to = { ...over, turns: over.turns.map((q) => q.clone()) };
      to.turns[0].setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI + slightly);
      const way = new Passage(walker, stand, to);
      const head = at(way.at(way.seconds / 2, to))[rig.index.get("head")!];
      expect(head.z).toBeGreaterThan(0.3);
    }
  });

  it("goes on from the way it takes over, as fast as that was", () => {
    const [stand, squat, plank] = [pose("stand"), pose("squat_bottom"), pose("plank")];
    const first = new Passage(walker, stand, squat);
    const step = 1 / 240;
    const [now, before] = [first.at(0.2, squat), first.at(0.2 - step, squat)];
    const next = new Passage(walker, now, plank, { before: { posed: before, step } });
    expect(apart(next.at(0, plank), now)).toBeLessThan(1e-6);
    const [was, is] = [hips(now).sub(hips(before)), hips(next.at(step, plank)).sub(hips(now))];
    expect(was.length()).toBeGreaterThan(1e-3);
    expect(is.distanceTo(was)).toBeLessThan(0.4 * was.length());
    expect(new Passage(walker, now, plank).at(step, plank).root).not.toEqual(next.at(step, plank).root);
  });

  it("goes to where the pose is by then: a clip chosen may play already", () => {
    const [stand, squat, high] = [pose("stand"), pose("squat_stand"), pose("arms_overhead")];
    const way = new Passage(walker, stand, squat);
    expect(apart(way.at(way.seconds * 0.9, high), high)).toBeLessThan(0.05);
  });
});
