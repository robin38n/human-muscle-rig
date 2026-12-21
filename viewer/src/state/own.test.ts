import { describe, expect, it } from "vitest";
import { tidyAngles } from "../debug";
import { type Held, Holds, toTarget } from "../engine/holds";
import { reachOf } from "../engine/keys";
import type { Hold, Vec3 } from "../engine/meta";
import { type Angles, Rig, fromRotations } from "../engine/rig";
import { examples, meta, surfaces } from "./harness";
import { OwnPose } from "./own.svelte";

// The own pose on the rig alone: the figure it is shown on is the rig's joints, its lowest point their lowest.
describe.skipIf(!meta || !examples || !surfaces)("the own pose", () => {
  if (!meta) return;
  const m = meta;
  const rig = new Rig(m);
  const placer = new Holds(m, rig, (name) => surfaces![name]);
  const lowest = (angles: Angles, root: Vec3) =>
    Math.min(...rig.world(rig.solve(angles), root).position.map((p) => p.y));
  const own = () => {
    let shown = { angles: {} as Angles, root: [0, 0, 0] as Vec3, times: 0 };
    const o = new OwnPose(rig, m, placer, {
      show: (angles, root) => (shown = { angles, root, times: shown.times + 1 }),
      lowest: () => lowest(shown.angles, shown.root),
      record: () => {},
    });
    return { o, shown: () => shown };
  };
  // taken over from an example pose, as the figure takes over what it shows: its holds pinned there, its limbs that reach
  const from = (name: string) => {
    const { o, shown } = own();
    const { rotations, rootTranslation } = m.poses[name];
    const q = fromRotations(rig, rotations);
    const holds = m.poses[name].hold ? o.heldIn(m.poses[name].hold!, rig.world(q, rootTranslation)) : null;
    const reach = reachOf(examples!.poses![name].reach, rig);
    o.start(tidyAngles(rig.anglesOf(q)), rootTranslation, { holds, reach });
    return { o, shown };
  };
  const at = (o: OwnPose, anchor: string) =>
    placer.at(placer.anchors.get(anchor)!, rig.world(rig.solve(o.angles!), o.rootTranslation));
  const bend = (o: OwnPose, joint: string, by: number) =>
    o.edit({ ...o.angles!, [joint]: { ...o.angles![joint], flexion: (o.angles![joint]?.flexion ?? 0) + by } });
  const without = (o: OwnPose, ...names: string[]) => o.holds!.filter((h) => !names.includes(h.anchor.name));
  const pinned = (o: OwnPose, name: string): Held => {
    const anchor = placer.anchors.get(name)!;
    return { anchor, target: toTarget("point", at(o, name)) };
  };
  const FEET = ["heel_r", "ball_r", "heel_l", "ball_l"];

  it("bends the legs to their held feet and keeps them there; a heel let go ends that leg's reach", () => {
    const { o } = from("squat_bottom");
    expect([o.holds!.map((h) => h.anchor.name), o.reach]).toEqual([
      ["heel_r", "heel_l", "ball_r", "ball_l"],
      ["thigh_r", "thigh_l"],
    ]);
    expect(o.base).toEqual({ angles: o.angles, rootTranslation: o.rootTranslation, holds: o.holds, reach: o.reach });
    const feet = FEET.map((a) => at(o, a));
    const hips = o.rootTranslation[1];
    bend(o, "shin_r", 6);
    bend(o, "shin_l", 6);
    expect(o.rootTranslation[1]).toBeLessThan(hips - 0.01); // sinks
    FEET.forEach((a, k) => expect(at(o, a).distanceTo(feet[k]), a).toBeLessThan(1e-4));
    o.hold(without(o, "heel_r"));
    expect([o.heldOn("heel_r"), o.canReach("thigh_r"), o.reach]).toEqual([null, false, ["thigh_l"]]);
    o.setReach("thigh_r", true); // refused
    expect(o.reach).toEqual(["thigh_l"]);
    o.hold([...o.holds!, pinned(o, "heel_r")]);
    o.setReach("thigh_r", true);
    expect([o.heldOn("heel_r"), o.reach]).toEqual(["pin", ["thigh_l", "thigh_r"]]);
    o.reset();
    expect([o.heldOn("heel_r"), o.reach, o.angles]).toEqual(["floor", ["thigh_r", "thigh_l"], o.base!.angles]);
  });

  it("bends an arm to its hand where one anchor of it is held, and keeps the hand there", () => {
    const { o } = from("pike");
    expect([o.arms, o.reach]).toEqual([
      ["upper_arm_r", "upper_arm_l"],
      ["upper_arm_r", "upper_arm_l"],
    ]);
    // the legs need heel and ball, and only the balls are held
    expect(["upper_arm_r", "upper_arm_l", "thigh_r"].map((joint) => o.canReach(joint))).toEqual([true, true, false]);
    const palms = ["flat_palm_r", "flat_palm_l"].map((a) => at(o, a));
    const before = o.angles!.forearm_r?.flexion ?? 0;
    bend(o, "forearm_r", 2);
    bend(o, "forearm_l", 2);
    palms.forEach((p, k) => expect(at(o, ["flat_palm_r", "flat_palm_l"][k]).distanceTo(p)).toBeLessThan(1e-4));
    expect(o.angles!.forearm_r?.flexion ?? 0).not.toBe(before + 2); // the elbow is bent by what the hand needs
    o.setReach("upper_arm_r", false); // the arm stays as it is set, and the hand goes with it
    bend(o, "forearm_r", -4);
    expect(at(o, "flat_palm_r").distanceTo(palms[0])).toBeGreaterThan(1e-3);
    // a hand held at two places, or at none: it reaches no more
    o.setReach("upper_arm_r", true);
    o.hold([...o.holds!, pinned(o, "palm_r")]);
    expect([o.canReach("upper_arm_r"), o.reach]).toEqual([false, ["upper_arm_l"]]);
    o.hold(without(o, "palm_r", "flat_palm_l"));
    expect([o.canReach("upper_arm_l"), o.reach]).toEqual([false, []]);
  });

  it("keeps the root through an edit and sets a free figure down on the floor at its end", () => {
    const { o, shown } = own();
    o.start({ thigh_r: { flexion: 40 } }, [0, 0.5, 0], { place: true });
    expect(lowest(o.angles!, o.rootTranslation)).toBeCloseTo(0, 6);
    const root = o.rootTranslation;
    bend(o, "thigh_l", -30);
    expect(o.rootTranslation).toBe(root);
    o.end();
    expect(lowest(o.angles!, o.rootTranslation)).toBeCloseTo(0, 6);
    expect(shown().root).toBe(o.rootTranslation); // what is shown is what it holds
    o.edit({ ...o.angles!, shin_r: { flexion: 30 } }, true); // an edit that ends at once
    expect(lowest(o.angles!, o.rootTranslation)).toBeCloseTo(0, 6);
    o.clear();
    expect([o.angles, o.holds, o.reach]).toEqual([null, null, []]);
  });

  it("is placed by its holds, else on the floor, when they are let go of", () => {
    const { o } = from("plank");
    o.hold(null);
    expect([o.holds, o.reach]).toEqual([null, []]);
    expect(lowest(o.angles!, o.rootTranslation)).toBeCloseTo(0, 6);
  });

  it("comes back from a snapshot with what keeps it, pins and reaching feet included", () => {
    const { o } = from("squat_bottom");
    const kept = o.snapshot();
    const feet = FEET.map((a) => at(o, a));
    o.hold(null);
    o.restore(kept);
    expect(o.snapshot()).toEqual(kept);
    bend(o, "shin_r", 4); // the feet stay where the snapshot had them pinned
    FEET.forEach((a, k) => expect(at(o, a).distanceTo(feet[k]), a).toBeLessThan(1e-4));
  });

  it("takes a frame's holds as pins where its anchors are in that frame", () => {
    const { o } = own();
    const { rotations, rootTranslation } = m.poses.squat_bottom;
    const q = fromRotations(rig, rotations);
    const angles = tidyAngles(rig.anglesOf(q));
    const pins = Object.fromEntries(Object.keys(m.poses.squat_bottom.hold!).map((a) => [a, { kind: "pin" }]));
    o.keep(angles, pins as Hold, ["thigh_r", "thigh_l"], q, rootTranslation);
    expect([o.holds!.map((h) => h.target.kind), o.reach]).toEqual([Array(4).fill("point"), ["thigh_r", "thigh_l"]]);
    expect(o.base!.angles).toBe(o.angles);
    o.keep(angles, null, ["thigh_r"], null, [0, 1, 0]); // without a frame: on the floor, reaching nothing
    expect([o.holds, o.reach, lowest(o.angles!, o.rootTranslation) < 1e-6]).toEqual([null, [], true]);
  });

  it("changes one hold in its place and keeps the others; a new one comes last", () => {
    const { o } = from("squat_bottom");
    const held = () => o.holds!.map((h) => `${h.anchor.name} ${o.heldOn(h.anchor.name)}`);
    const was = held();
    const heel = placer.anchors.get("heel_r")!;
    o.holdOn(heel, toTarget("point", at(o, "heel_r")));
    expect(held()).toEqual(was.map((h) => (h.startsWith("heel_r ") ? "heel_r pin" : h)));
    o.holdOn(heel, null);
    expect(held()).toEqual(was.filter((h) => !h.startsWith("heel_r ")));
    o.holdOn(heel, toTarget("point", at(o, "heel_r")));
    expect(held().at(-1)).toBe("heel_r pin");
  });
});
