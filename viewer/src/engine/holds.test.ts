import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { DEGREES, METRES, built, degrees, meta, metres, shipped } from "./built";
import { type Reach, clipFrames } from "./clipframes";
import { type Held, type Skin, type Target, Holds, toTarget, turned } from "./holds";
import type { Hold, HoldTarget, PortsFile, Quat, Vec3 } from "./meta";
import { centreOfMass, segmentsOf } from "./mass";
import { type Angles, Rig, fromRotations } from "./rig";
import { drag, handlePoint, handles } from "./solver";

// The built model and the pipeline's placements (run the pipeline first); those tests skip without them.
const ports: PortsFile | null = shipped(meta?.files.ports);
interface Placed {
  rotations: Quat[];
  lift: number;
  hold: Hold;
  turn: Quat;
  rootTranslation: Vec3;
  reach?: string[];
  placed?: Quat[]; // with legs that reach: the rotations the placement and the bent legs give
}
interface PlacedClip {
  fps: number;
  holds: { time: number; hold: Hold }[];
  lift: number[];
  rotations: Quat[][];
  turns: Quat[];
  rootTranslation: Vec3[];
  reach?: Reach;
  placed?: Quat[][];
}
const reference: {
  jointNames: string[];
  poses: Record<string, Placed>;
  clips: Record<string, PlacedClip>;
  surfaces: Record<string, Skin>;
} | null = built("build/verify/holds.json");

const quats = (rotations: Quat[]) => rotations.map((q) => new THREE.Quaternion(...q).normalize());
const plane = (y: number): HoldTarget => ({ kind: "plane", prop: "floor", point: [0, y, 0], normal: [0, 1, 0] });

describe.skipIf(!meta)("holds on the built model", () => {
  if (!meta) return;
  const rig = new Rig(meta);
  // one region anchor: the hand's surface as a cube of points round the right hand joint, bound to it
  const hand = rig.joints[rig.index.get("hand_r")!].position;
  const cube: Skin = { positions: [], joints: [], weights: [] };
  for (const corner of [0, 1, 2, 3, 4, 5, 6, 7]) {
    const at = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1].map((b) => 0.02 * (2 * b - 1));
    (cube.positions as number[]).push(hand.x + at[0], hand.y + at[1], hand.z + at[2]);
    (cube.joints as number[]).push(rig.index.get("hand_r")!, 0, 0, 0);
    (cube.weights as number[]).push(1, 0, 0, 0);
  }
  const holds = new Holds({ ...meta!, anchors: { ...meta!.anchors, fist: { region: ["hand_r"] } } }, rig, () => cube);

  it("puts a region on a plane with its lowest point", () => {
    const q = rig.solve({ upper_arm_r: { abduction: 90 } });
    const floor = plane(0.5);
    const { turn, root } = holds.pose(q, { fist: floor });
    expect(turn.equals(new THREE.Quaternion())).toBe(true);
    const world = rig.world(q, root);
    const lowest = holds.at(holds.anchors.get("fist")!, world, holds.targets({ fist: floor })[0].target as Target);
    expect(lowest.y).toBeCloseTo(0.5, 9);
    expect(root[0]).toBe(0);
    expect(root[2]).toBe(0);
  });

  it("turns a figure placed by gravity about its bar until its centre of mass hangs under it, and refuses by name", () => {
    const q = rig.solve({
      upper_arm_r: { flexion: 168 },
      upper_arm_l: { flexion: 168 },
      thigh_r: { flexion: 90 },
      thigh_l: { flexion: 90 },
    });
    const bar: HoldTarget = { kind: "line", prop: "bar", point: [0, 2.3, 0], axis: [1, 0, 0] };
    const segments = segmentsOf(meta!, rig);
    const centre = ({ turn, root }: { turn: THREE.Quaternion; root: Vec3 }) =>
      centreOfMass(segments, rig.world(turned(q, turn), root));
    const written = holds.pose(q, { palm_r: bar, palm_l: bar });
    const placed = holds.pose(q, { palm_r: bar, palm_l: bar }, 0, [], true);
    expect(centre(written).z).toBeGreaterThan(0.1); // the legs raised in front, the trunk upright
    expect(Math.abs(centre(placed).z)).toBeLessThan(1e-9);
    expect(centre(placed).y).toBeLessThan(2.3);
    const spin = placed.turn.clone().multiply(written.turn.clone().invert());
    expect(Math.hypot(spin.y, spin.z)).toBeLessThan(1e-9); // about the bar
    const world = rig.world(turned(q, placed.turn), placed.root);
    for (const name of ["palm_r", "palm_l"]) {
      const p = holds.at(holds.anchors.get(name)!, world);
      expect(Math.hypot(p.y - 2.3, p.z), name).toBeLessThan(1e-9);
    }
    const floor = plane(0);
    expect(() => holds.pose(q, { palm_r: bar }, 0, [], true)).toThrow("its holds leave more than one turn free");
    expect(() => holds.pose(q, { heel_r: floor, ball_r: floor, heel_l: floor, ball_l: floor }, 0, [], true)).toThrow(
      "about an upright axis",
    );
    expect(() => holds.pose(q, {}, 0, [], true)).toThrow("plumb needs a hold");
  });

  it("keeps a hold that a translation meets without turning, and turns where it does not", () => {
    const q = rig.solve({ thigh_r: { flexion: 40 } });
    const bar: HoldTarget = { kind: "line", prop: "bar", point: [0, 2.3, 0], axis: [1, 0, 0] };
    const hang = holds.pose(q, { palm_r: bar, palm_l: bar });
    expect(hang.turn.equals(new THREE.Quaternion())).toBe(true);
    const floor = plane(0);
    // three points lie on a plane in any pose; a fourth only where the pose puts it there
    const three = { flat_palm_r: floor, flat_palm_l: floor, ball_r: floor };
    const lying = rig.solve({ root: { flexion: 80 }, upper_arm_r: { flexion: 70 }, upper_arm_l: { flexion: 90 } });
    const placed = holds.pose(lying, three);
    const world = rig.world(turned(lying, placed.turn), placed.root);
    for (const name of Object.keys(three)) {
      expect(holds.at(holds.anchors.get(name)!, world).y, name).toBeCloseTo(0, 6);
    }
    expect(placed.turn.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.01);
  });

  it("rests the heel of the palm on top of a bar and rolls a hand in the false grip over it at its angle to the bar", () => {
    // the poses of tests/data/muscle_up.yaml without legs and head (ADR 30)
    const bar: HoldTarget = { kind: "line", prop: "bar", point: [0, 2.3, 0], axis: [1, 0, 0] };
    const sides = (angles: Angles): Angles =>
      Object.fromEntries(
        Object.entries(angles).flatMap(([j, a]) =>
          j === "root"
            ? [[j, a]]
            : [
                [`${j}_r`, a],
                [`${j}_l`, a],
              ],
        ),
      );
    const written: Angles[] = [
      { upper_arm: { abduction: 160, flexion: 10 }, radius: { supination: -5 }, hand: { flexion: 55, deviation: -15 } },
      {
        root: { flexion: -25 },
        scapula: { elevation: -9 },
        upper_arm: { flexion: -15.1, abduction: 11.9, rotation: -7.6, horizontal: 5.5 },
        forearm: { flexion: 101 },
        radius: { supination: -134 },
        hand: { flexion: 32.4, deviation: 25.8 },
      },
      {
        root: { flexion: 25 },
        upper_arm: { flexion: -8.8, abduction: 19.3, rotation: -28.5, horizontal: -11.6 },
        forearm: { flexion: 99.2 },
        radius: { supination: -134.5 },
        hand: { flexion: 24.2, deviation: 26.5 },
      },
      {
        root: { flexion: 12 },
        scapula: { elevation: -10 },
        upper_arm: { flexion: 10.1, abduction: -0.4, rotation: -61.3, horizontal: 4.2 },
        forearm: { flexion: -2.4 },
        radius: { supination: -114.2 },
        hand: { flexion: -32.3, deviation: 8.8 },
      },
    ];
    const keys = written.map((angles) => rig.solve(sides(angles)));
    const offBar = (p: THREE.Vector3) => Math.hypot(p.y - 2.3, p.z);
    const support = holds.pose(keys[3], { palm_heel_r: bar, palm_heel_l: bar });
    const onTop = rig.world(turned(keys[3], support.turn), support.root);
    for (const side of ["_r", "_l"]) {
      const heel = holds.anchors.get(`palm_heel${side}`)!;
      expect(offBar(holds.at(heel, onTop)), side).toBeLessThan(1e-9);
      // on top: the wrist above the bar, the palm facing down onto it
      expect(onTop.position[heel.joint!].y, side).toBeGreaterThan(2.3 + 0.014);
      expect(heel.facing!.clone().applyQuaternion(onTop.rotation[heel.joint!]).y, side).toBeLessThan(0);
    }
    const frames = keys
      .slice(1)
      .flatMap((key, k) => [0, 1, 2, 3, 4, 5].map((f) => keys[k].map((q, j) => q.clone().slerp(key[j], f / 6))));
    const grip = { false_grip_r: bar, false_grip_l: bar };
    const reach: Reach = [{ time: 0, reach: ["upper_arm_r", "upper_arm_l"] }];
    const placed = [
      ...clipFrames(holds, { rotations: frames, holds: [{ time: 0, hold: grip }], lift: frames.map(() => 0), reach }),
    ];
    const world = placed.map(({ rotations, root }) => rig.world(rotations!, root));
    for (const side of ["_r", "_l"]) {
      const anchor = holds.anchors.get(`false_grip${side}`)!;
      const hand = anchor.joint!;
      const along = new THREE.Vector3(1, 0, 0).applyQuaternion(world[0].rotation[hand].clone().invert());
      let rolled = 0;
      world.forEach((w, f) => {
        expect(holds.at(anchor, w).distanceTo(holds.at(anchor, world[0])), `${side} frame ${f}`).toBeLessThan(1e-6);
        expect(along.clone().applyQuaternion(w.rotation[hand]).x, `${side} frame ${f}`).toBeGreaterThan(1 - 1e-9);
        rolled = Math.max(rolled, degrees(w.rotation[hand], world[0].rotation[hand]));
      });
      expect(rolled, side).toBeGreaterThan(60);
    }
  }, 20000);

  it("describes the holds of an own pose for the saved state and takes them back, props and pins as they are", () => {
    for (const name of ["wall_sit", "chin_up_hang", "plank"]) {
      const held = holds.targets(meta!.poses[name].hold!) as Held[];
      const saved = JSON.parse(JSON.stringify(holds.describe(held)));
      expect(holds.targets(saved), name).toEqual(held);
    }
    const pin = { anchor: holds.anchors.get("palm_r")!, target: toTarget("point", new THREE.Vector3(0.1, 1, 0.2)) };
    const saved = holds.describe([pin]);
    expect(saved).toEqual({ palm_r: { kind: "point", point: [0.1, 1, 0.2] } });
    expect(holds.targets(saved)).toEqual([pin]);
  });

  it("stops turning when the worst hold comes no closer, such as a lowest point that flips between two vertices", () => {
    const q = rig.solve({ root: { flexion: 80 }, upper_arm_r: { flexion: 70 }, upper_arm_l: { flexion: 90 } });
    const floor = plane(0);
    const hold = { flat_palm_r: floor, flat_palm_l: floor, ball_r: floor, fist: floor };
    const steady = holds.placement(q, holds.targets(hold) as Held[]);
    // the fist's cube jumps by 2 µm from one look to the next: no turn meets it closer than that
    let looks = 0;
    const flipping = new Holds({ ...meta!, anchors: { ...meta!.anchors, fist: { region: ["hand_r"] } } }, rig, () => {
      const jump = looks++ % 2 ? 2e-6 : 0;
      return { ...cube, positions: (cube.positions as number[]).map((v, i) => (i % 3 === 1 ? v + jump : v)) };
    });
    const placed = flipping.placement(q, flipping.targets(hold) as Held[]);
    expect(looks).toBeLessThan(20);
    expect(metres(placed.root, steady.root)).toBeLessThan(1e-4);
    expect(degrees(placed.turn, steady.turn)).toBeLessThan(DEGREES);
  });

  // an own pose edited in the viewer: the angles of a shipped pose, placed anew by its holds
  const edited = (pose: string, change: Angles) => {
    const { rotations, rootTranslation, hold } = meta!.poses[pose];
    const angles = { ...rig.anglesOf(fromRotations(rig, rotations)), ...change };
    const held = holds.targets(hold!) as Held[];
    const posed = (a: Angles) => {
      const q = rig.solve(a);
      const { turn, root } = holds.placement(q, held, { near: rootTranslation });
      return rig.world(turned(q, turn), root);
    };
    const off = (world: ReturnType<typeof posed>) =>
      Math.max(
        ...held.map(({ anchor, target }) => {
          const p = holds.at(anchor, world, target).sub(target.point);
          return Math.hypot(
            ...[0, 1, 2].map((r) => [0, 1, 2].reduce((s, c) => s + target.fixes[3 * r + c] * p.getComponent(c), 0)),
          );
        }),
      );
    return { angles, posed, off };
  };

  it("keeps palms and balls on the floor when both elbows bend, not quite when one does", () => {
    const both = edited("plank", { forearm_r: { flexion: 60 }, forearm_l: { flexion: 60 } });
    expect(both.off(both.posed(both.angles))).toBeLessThan(1e-5);
    // four points on one plane fix three directions: bent on one side they leave the plane, and least squares shares out the difference
    const one = edited("plank", { forearm_r: { flexion: 60 } });
    const off = one.off(one.posed(one.angles));
    expect(off).toBeGreaterThan(0.01);
    expect(off).toBeLessThan(0.05);
  });

  it("drags a handle with the figure placed by its holds", () => {
    // the elbow of a hanging figure: the hands stay on the bar, so the body swings as the arm moves
    const { angles, posed, off } = edited("chin_up_hang", {});
    const elbow = handles(rig).find((h) => h.id === "elbow_r")!;
    const moved = { ...angles, upper_arm_r: { ...angles.upper_arm_r, flexion: angles.upper_arm_r.flexion - 20 } };
    const target = handlePoint(rig, posed(moved), elbow);
    const without = handlePoint(rig, rig.world(rig.solve(moved), meta!.poses.chin_up_hang.rootTranslation), elbow);
    expect(without.distanceTo(target)).toBeGreaterThan(0.05);
    // two moves of the pointer, each with the steps that the viewer gives one
    const near = drag(rig, angles, [0, 0, 0], elbow, target, 16, posed);
    const next = drag(rig, near, [0, 0, 0], elbow, target, 16, posed);
    expect(handlePoint(rig, posed(next), elbow).distanceTo(target)).toBeLessThan(0.005);
    expect(off(posed(next))).toBeLessThan(1e-5);
  });
});

describe.skipIf(!meta || !reference)("placement as the pipeline's", () => {
  if (!meta || !reference) return;
  const rig = new Rig(meta);
  const surfaces = reference?.surfaces ?? {};
  const holds = new Holds(meta!, rig, (name) => surfaces[name]);

  it("lists the joints in the same order", () => {
    expect(rig.joints.map((j) => j.name)).toEqual(reference!.jointNames);
  });

  const worst = (a: THREE.Quaternion[], b: Quat[]) => Math.max(...quats(b).map((r, j) => degrees(a[j], r)));

  it("places every held pose, and bends the legs that reach", () => {
    expect(Object.keys(reference!.poses).length).toBeGreaterThan(0);
    expect(Object.values(reference!.poses).some((pose) => pose.reach)).toBe(true);
    for (const [name, pose] of Object.entries(reference!.poses)) {
      const q = quats(pose.rotations);
      const { turn, root, rotations } = holds.pose(q, pose.hold, pose.lift, pose.reach);
      expect(metres(root, pose.rootTranslation), name).toBeLessThan(METRES);
      expect(degrees(turn, new THREE.Quaternion(...pose.turn).normalize()), name).toBeLessThan(DEGREES);
      expect(rotations === undefined, name).toBe(pose.placed === undefined);
      if (rotations) expect(worst(rotations, pose.placed!), name).toBeLessThan(DEGREES);
    }
  });

  it("rests a figure held by its whole surface where its centre of mass lies over what touches, given the masses", () => {
    const lying = Object.entries(reference!.poses).filter(([, p]) => Object.keys(p.hold).join() === "body");
    expect(lying.map(([name]) => name)).toContain("supine_rest");
    const unweighed = new Holds({ ...meta!, masses: undefined }, rig, (name) => surfaces[name]);
    for (const [name, pose] of lying) {
      const q = quats(pose.rotations);
      const held = holds.targets(pose.hold) as Held[];
      expect(holds.lying(held), name).toBe(true);
      expect(unweighed.lying(held), name).toBe(false); // without the metadata's masses: on its lowest point
      // at rest: rested again from where it lies, it does not turn
      const { turn, root } = holds.pose(q, pose.hold);
      const again = holds.rest(turned(q, turn), held[0], root);
      expect(degrees(again.turn, new THREE.Quaternion()), name).toBeLessThan(1e-3);
      expect(metres(again.root, root), name).toBeLessThan(1e-6);
    }
  });

  it("leaves the shipped held poses where they are: their placement is in them", () => {
    for (const [name, pose] of Object.entries(meta!.poses)) {
      if (!pose.hold) continue;
      const { turn, root } = holds.pose(fromRotations(rig, pose.rotations), pose.hold);
      expect(metres(root, pose.rootTranslation), name).toBeLessThan(METRES);
      expect(degrees(turn, new THREE.Quaternion()), name).toBeLessThan(DEGREES);
    }
  });

  it("keeps an own pose taken over from the squat's first frame as the clip places the frames after it", () => {
    // Each frame of the squat as named angles (the pipeline's frames slerp a knee off what its two rotations reach,
    // so they are read back first), placed by `clipFrames`; and an own pose taken over at the first frame, given the
    // angles of each frame in turn with the turn it has, as a hand moving its joints would. Heel and ball are pinned
    // where they stand, the legs reach.
    const clip = reference!.clips.squat;
    const frames = clip.rotations.map((r) => rig.solve(rig.anglesOf(quats(r))));
    const placed = [...clipFrames(holds, { ...clip, rotations: frames, holds: clip.holds })];
    const pose = (f: number) => placed[f].rotations!;
    const start = rig.world(pose(0), placed[0].root);
    const reach = clip.reach![0].reach;
    const fixed = holds.pinned(holds.targets(clip.holds[0].hold) as Held[], reach, start);
    expect(fixed.map((h) => h.target.kind)).toEqual(["point", "point", "point", "point"]);
    const legs = holds.limbs.legs(reach, fixed, start);
    let near = placed[0].root;
    let turn = new THREE.Quaternion();
    frames.forEach((q, f) => {
      const angles = rig.anglesOf(q);
      angles.root = rig.decompose(0, turn.clone().multiply(q[0])); // the turn it has kept so far
      const kept = holds.keep(angles, fixed, legs, near);
      const now = rig.solve(kept.angles);
      [near, turn] = [kept.root, now[0].clone().multiply(q[0].clone().invert())];
      expect(metres(kept.root, placed[f].root), `frame ${f}`).toBeLessThan(METRES);
      expect(Math.max(...now.map((r, j) => degrees(r, pose(f)[j]))), `frame ${f}`).toBeLessThan(DEGREES);
    });
    // and those frames are near the pipeline's: they differ by what the slerp takes the knee off its two rotations
    const off = Math.max(...placed.map((p, f) => metres(p.root, clip.rootTranslation[f])));
    expect(off).toBeLessThan(0.01);
  }, 120000);

  it("keeps the feet of an own pose where they stand while its knees bend, the soles flat", () => {
    const pose = reference!.poses.squat_bottom;
    const world = rig.world(quats(pose.placed!), pose.rootTranslation);
    const fixed = holds.pinned(holds.targets(pose.hold) as Held[], pose.reach!, world);
    const legs = holds.limbs.legs(pose.reach!, fixed, world);
    const angles = rig.anglesOf(quats(pose.placed!));
    // taken over, it stays as it is
    const kept = holds.keep(angles, fixed, legs, pose.rootTranslation);
    expect(metres(kept.root, pose.rootTranslation)).toBeLessThan(1e-6);
    expect(worst(rig.solve(kept.angles), pose.placed!)).toBeLessThan(DEGREES);
    // the knees bent 6° further and the trunk forward: the figure sinks, heel and ball stay on their pins
    const bent: Angles = { ...kept.angles, spine_03: { flexion: 10 } };
    for (const side of ["_r", "_l"])
      bent[`shin${side}`] = { ...bent[`shin${side}`], flexion: bent[`shin${side}`].flexion + 6 };
    const after = holds.keep(bent, fixed, legs, kept.root);
    expect(after.root[1]).toBeLessThan(kept.root[1] - 0.01);
    const moved = rig.world(rig.solve(after.angles), after.root);
    for (const { anchor, target } of fixed) {
      expect(holds.at(anchor, moved).distanceTo(target.point), anchor.name).toBeLessThan(1e-5);
    }
    for (const { joints, keep } of legs) {
      const [[across, kept]] = keep;
      const sole = across.clone().applyQuaternion(moved.rotation[joints[2]]);
      expect(Math.abs(sole.dot(kept.clone().normalize()) - 1)).toBeLessThan(1e-8);
    }
  });

  it("keeps the palms of arms that reach where they came down, each with its whole turn", () => {
    const clip = ports!.clips.arms_reach; // the port reference's clip whose arms reach the floor (pipeline/ports.py)
    expect(clip.reach).toEqual([{ time: 0, reach: ["upper_arm_r", "upper_arm_l"] }]);
    const frames = [...Array(clip.frames).keys()].map((f) =>
      rig.joints.map((j) => (clip.sampled[j.name] ? quats([clip.sampled[j.name][f]])[0] : new THREE.Quaternion())),
    );
    const placed = [...clipFrames(holds, { ...clip, rotations: frames, holds: clip.holds! })];
    const first = rig.world(placed[0].rotations!, placed[0].root);
    for (const name of ["flat_palm_r", "flat_palm_l"]) {
      const palm = holds.anchors.get(name)!;
      placed.forEach(({ rotations, root }, f) => {
        const world = rig.world(rotations!, root);
        expect(holds.at(palm, world).distanceTo(holds.at(palm, first)), `${name} frame ${f}`).toBeLessThan(1e-6);
        const turned = degrees(world.rotation[palm.joint!], first.rotation[palm.joint!]);
        expect(turned, `${name} frame ${f}`).toBeLessThan(1e-4);
      });
    }
  });

  it("does not bend a nearly straight elbow back to its hand", () => {
    const pose = reference!.poses.pike;
    const angles = rig.anglesOf(quats(pose.placed!));
    for (const side of ["_r", "_l"]) angles[`forearm${side}`] = { ...angles[`forearm${side}`], flexion: 1 };
    const q = rig.solve(angles);
    const world = rig.world(q, pose.rootTranslation);
    const fixed = holds.pinned(holds.targets(pose.hold) as Held[], pose.reach!, world);
    const legs = holds.limbs.legs(pose.reach!, fixed, world);
    const [x, y, z] = pose.rootTranslation;
    const { rotations } = holds.limbs.bend(q, [x, y + 0.005, z], legs); // farther from the floor than the arms reach
    for (const side of ["_r", "_l"]) expect(rig.anglesOf(rotations)[`forearm${side}`]?.flexion ?? 0).toBeCloseTo(0, 2);
  });

  it("keeps the palms of an own pose where they lie while its elbows bend, its angles describing what is shown", () => {
    const pose = reference!.poses.pike;
    const world = rig.world(quats(pose.placed!), pose.rootTranslation);
    const fixed = holds.pinned(holds.targets(pose.hold) as Held[], pose.reach!, world);
    expect(fixed.map((h) => [h.anchor.name, h.target.kind])).toEqual([
      ["flat_palm_r", "point"],
      ["flat_palm_l", "point"],
      ["ball_r", "plane"],
      ["ball_l", "plane"],
    ]);
    const legs = holds.limbs.legs(pose.reach!, fixed, world);
    expect(legs.map((leg) => leg.knee)).toEqual([null, null]);
    const kept = holds.keep(rig.anglesOf(quats(pose.placed!)), fixed, legs, pose.rootTranslation);
    const bent: Angles = { ...kept.angles };
    for (const side of ["_r", "_l"]) bent[`forearm${side}`] = { flexion: (bent[`forearm${side}`]?.flexion ?? 0) + 10 };
    const after = holds.keep(bent, fixed, legs, kept.root);
    const moved = rig.world(rig.solve(after.angles), after.root);
    for (const { anchor, target } of fixed.slice(0, 2)) {
      expect(holds.at(anchor, moved).distanceTo(target.point), anchor.name).toBeLessThan(1e-5);
      const hand = anchor.joint!;
      expect(degrees(moved.rotation[hand], world.rotation[hand]), anchor.name).toBeLessThan(1e-3);
    }
    expect(after.angles.forearm_r.flexion).toBeGreaterThan((kept.angles.forearm_r?.flexion ?? 0) + 5);
  });

  // the second of two frames, whose first is placed by `hold`, with the limbs of `reach` bent to it in both
  const second = (first: Angles, then: Angles, hold: Hold, reach: string[]) => {
    const rotations = [rig.solve(first), rig.solve(then)];
    const clip = { rotations, holds: [{ time: 0, hold }], lift: [0, 0], reach: [{ time: 0, reach }] };
    return [...clipFrames(holds, clip)][1];
  };
  const twins = (angles: Angles): Angles =>
    Object.fromEntries(Object.entries(angles).flatMap(([joint, a]) => [`${joint}_r`, `${joint}_l`].map((j) => [j, a])));

  it("solves root and limbs from where the limbs reached alone: hands and feet flat, then the elbows bent 30°", () => {
    const straight = {
      root: { flexion: 125 },
      ...twins({
        scapula: { protraction: 5 },
        upper_arm: { flexion: 150, abduction: 5.4, rotation: -32.3 },
        radius: { supination: -140.71 },
        hand: { flexion: -68.93, deviation: 3.19 },
        thigh: { flexion: 100, rotation: -10 },
        foot: { dorsiflexion: 15 },
        toes: { extension: 50 },
      }),
    };
    const floor = Object.fromEntries(
      Object.keys(twins({ flat_palm: {}, heel: {}, ball: {} })).map((a) => [a, plane(0)]),
    );
    const bent = { ...straight, ...twins({ forearm: { flexion: 30 } }) };
    const { root, rotations } = second(straight, bent, floor, ["thigh_r", "thigh_l", "upper_arm_r", "upper_arm_l"]);
    // what `pipeline motion` bakes for the second frame: the root translation and the right limbs' local rotations
    const baked: Record<string, Quat> = {
      thigh_r: [-0.778035, 0.123056, -0.063745, 0.612744],
      shin_r: [0.010337, 0.003705, -0.000959, 0.999939],
      foot_r: [-0.241015, -0.08641, -0.08912, 0.96255],
      upper_arm_r: [-0.607995, -0.295691, -0.324361, 0.661588],
      forearm_r: [-0.426426, 0.084887, -0.059135, 0.898587],
      radius_r: [0.088998, 0.948042, -0.197472, 0.233023],
      hand_r: [0.36187, -0.130004, 0.102866, 0.91737],
    };
    expect(metres(root, [0, 1.363537, 0.11857])).toBeLessThan(METRES);
    for (const [joint, q] of Object.entries(baked)) {
      expect(degrees(rotations![rig.index.get(joint)!], quats([q])[0]), joint).toBeLessThan(DEGREES);
    }
  });

  it("refuses, as the pipeline does, an arm asked 240° forward and bent 150° while both hands stay on a bar", () => {
    const hang = twins({
      upper_arm: { flexion: 168.4, abduction: -5.3 },
      radius: { supination: -3.3 },
      hand: { flexion: 2.9, deviation: -18.8 },
      foot: { dorsiflexion: -20 },
    });
    const bar: HoldTarget = { kind: "line", prop: "bar", point: [0, 2.3, 0], axis: [1, 0, 0] };
    const bent = { ...hang, upper_arm_r: { flexion: 240, rotation: 60 }, forearm_r: { flexion: 150 } };
    expect(() => second(hang, bent, { palm_r: bar, palm_l: bar }, ["upper_arm_r", "upper_arm_l"])).toThrow(
      /frame 1\): upper_arm_r cannot reach: palm_r ends \d+\.\d mm off/,
    );
  });

  it("says which limb cannot reach its held place instead of bending it anywhere", () => {
    // hanging from the bar with the balls of the feet on the floor: the root keeps the feet, the arms cannot reach
    const hang = reference!.poses.chin_up_hang;
    const hold: Hold = { ...hang.hold, ball_r: plane(0), ball_l: plane(0) };
    expect(() => holds.pose(quats(hang.rotations), hold, 0, ["upper_arm_r", "upper_arm_l"])).toThrow(
      /upper_arm_r cannot reach: palm_r ends \d+\.\d mm off its target within the limits/,
    );
  }, 20000);

  it("places every frame of every held clip, and bends the legs that reach", () => {
    expect(Object.keys(reference!.clips).length).toBeGreaterThan(0);
    expect(Object.values(reference!.clips).some((clip) => clip.reach)).toBe(true);
    for (const [name, clip] of Object.entries(reference!.clips)) {
      const frames = clip.rotations.map(quats);
      const placed = [...clipFrames(holds, { ...clip, rotations: frames, holds: clip.holds })];
      placed.forEach(({ turn, root, rotations }, f) => {
        expect(metres(root, clip.rootTranslation[f]), `${name} frame ${f}`).toBeLessThan(METRES);
        const expected = new THREE.Quaternion(...clip.turns[f]).normalize();
        expect(degrees(turn, expected), `${name} frame ${f}`).toBeLessThan(DEGREES);
        if (clip.placed) expect(worst(rotations!, clip.placed[f]), `${name} frame ${f}`).toBeLessThan(DEGREES);
      });
    }
  }, 120000);
});
