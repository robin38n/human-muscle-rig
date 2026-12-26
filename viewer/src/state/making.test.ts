import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { DebugState } from "../debug";
import type { MotionFile, Vec3 } from "../engine/meta";
import type { Viewer } from "../state.svelte";
import { bone, examples, meta, rebuilt, stubBrowser, surfaces, viewer } from "./harness";
import { clipName } from "./making.svelte";

stubBrowser();

describe("the name typed for a clip", () => {
  it("loses its accents and what stands before its first letter", () => {
    expect(["Übung", "2 Schritte", " Gesäß 2 ", "_my clip", "42"].map(clipName)).toEqual([
      "ubung",
      "schritte",
      "gesass_2",
      "my_clip",
      "",
    ]);
  });
});

// ---- clips made in the viewer, from own poses as keys

// each clip is played anew after every change: under load these take seconds
describe.skipIf(!meta || !examples || !surfaces)("clips made in the viewer", { timeout: 120000 }, () => {
  const m = meta!;
  const setups = () => new Map(Object.keys(m.setups).map((name) => [name, new THREE.Group()]));
  const posed = () => viewer(m, "full", setups(), { motion: examples!, surface: (name) => surfaces![name] });
  const FEET = ["heel_r", "heel_l", "ball_r", "ball_l"];
  const anchorAt = (v: Viewer, anchor: string, q: THREE.Quaternion[], root: Vec3) =>
    v.figure.placer.at(v.figure.placer.anchors.get(anchor)!, v.figure.rig.world(q, root));
  const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));

  // A squat made from own poses: standing with the knees a little bent, held on the floor with the legs reaching; the
  // examples' half squat passed on the way down and up, as their squat passes it to stay over the feet; the bottom with
  // the arms raised and the feet pinned, held there; standing again. (Knees that reach within a degree of straight are
  // ADR 26's known limit.)
  function squat(v: Viewer) {
    v.maker.makeClip("squat");
    v.maker.goToKey(1); // the examples' half squat as the own pose
    v.maker.makeClip();
    v.maker.addKey(0.8);
    v.selectPose("squat_stand");
    v.setTab("joints");
    v.figure.own.setAngle("shin_r", "flexion", 6);
    v.figure.own.setAngle("shin_l", "flexion", 6);
    v.setTab("moves");
    v.maker.addKey(0);
    v.selectPose("squat_bottom");
    v.setTab("joints");
    v.figure.own.setAngle("upper_arm_r", "flexion", 100);
    v.figure.own.setAngle("upper_arm_l", "flexion", 100);
    for (const anchor of FEET) v.figure.setHold(anchor, "pin");
    v.setTab("moves");
    v.maker.addKey(1.6);
    v.maker.setKeyPass(1, true);
    v.maker.goToKey(2);
    v.maker.addKey(2.2); // unchanged: the same pose
    v.maker.goToKey(0);
    v.maker.addKey(3.2);
    v.maker.goToKey(1);
    v.maker.addKey(2.7);
    v.maker.setKeyPass(4, true);
    v.maker.setClipLoop(true);
  }

  it("makes a clip of own poses as keys, with their holds, pins and legs that reach, and plays it", () => {
    const { v, figures } = posed();
    squat(v);
    const made = v.maker.making!;
    expect(made.name).toBe("my_clip");
    expect(made.clip.keys.map((k) => [k.time, k.pose, !!k.pass])).toEqual([
      [0, "my_clip_2", false],
      [0.8, "my_clip_1", true],
      [1.6, "my_clip_3", false],
      [2.2, "my_clip_3", false],
      [2.7, "my_clip_1", true],
      [3.2, "my_clip_2", false],
    ]);
    const floor = { heel: { prop: "floor" }, ball: { prop: "floor" } };
    const pins = { heel: { pin: true }, ball: { pin: true } };
    expect(made.clip.keys.map((k) => k.hold)).toEqual([floor, floor, pins, pins, floor, floor]);
    expect(made.clip.keys.every((k) => JSON.stringify(k.reach) === '["thigh"]')).toBe(true);
    expect(Object.keys(made.poses).sort()).toEqual(["my_clip_1", "my_clip_2", "my_clip_3"]);
    expect(made.poses.my_clip_3.angles!.upper_arm_r.flexion).toBe(100);
    expect(made.clip.loop).toBe(true);

    expect(v.maker.madeProblem).toBe("");
    const clip = v.maker.made!;
    expect([clip.name, clip.duration, clip.loop, clip.frames.times.length]).toEqual(["my_clip", 3.2, true, 97]);
    expect([v.maker.madeKey, Object.keys(v.figure.clips)[0]]).toEqual(["making/my_clip", "making/my_clip"]);
    expect(v.figure.clips["making/my_clip"]).toBe(clip);
    expect(figures.lite.clips.get("making/my_clip")!.duration).toBeCloseTo(3.2, 6); // on both models
    // the feet stay where they stand in every frame
    const { rotations, rootTranslation } = clip.frames;
    for (const anchor of ["ball_r", "ball_l"]) {
      const first = anchorAt(v, anchor, rotations[0], rootTranslation[0]);
      const off = Math.max(...rotations.map((q, f) => anchorAt(v, anchor, q, rootTranslation[f]).distanceTo(first)));
      expect(off, anchor).toBeLessThan(1e-3);
    }
    v.selectClip("making/my_clip");
    v.scrub(1.6);
    expect(bone(figures.full, "shin_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(1.5);
    // the frame shown, taken over as a key with the hold the clip has then
    v.scrub(1.3);
    v.maker.addKey(1.3);
    expect(v.maker.making!.clip.keys[2]).toEqual({
      time: 1.3,
      pose: "my_clip_4",
      hold: { heel: { prop: "floor" }, ball: { prop: "floor" } },
      reach: ["thigh"],
    });
  });

  // A pike push-up made from own poses: the pike with both arms reaching, the elbows bent a little, the pike again.
  function pike(v: Viewer) {
    v.selectPose("pike");
    v.maker.makeClip();
    v.maker.addKey(0);
    v.setTab("joints");
    for (const side of ["_r", "_l"])
      v.figure.own.setAngle("forearm" + side, "flexion", (v.figure.own.angles!["forearm" + side]?.flexion ?? 0) + 2);
    v.setTab("moves");
    v.maker.addKey(1.2);
    v.maker.goToKey(0);
    v.maker.addKey(2.4);
    v.maker.setClipLoop(true);
  }

  it("switches the limbs that reach of a key, open where the clip holds their places there", () => {
    const { v } = posed();
    pike(v);
    expect(v.maker.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm"], ["upper_arm"], ["upper_arm"]]);
    expect(v.maker.madeProblem).toBe("");
    v.maker.goToKey(1);
    expect([0, 1, 2].map((k) => v.maker.keyReach(k))).toEqual(Array(3).fill(["upper_arm_r", "upper_arm_l"]));
    // the arms' hands are held (one anchor each), the legs' heels are not
    expect(["upper_arm_r", "upper_arm_l", "thigh_r", "thigh_l"].map((joint) => v.maker.canKeyReach(1, joint))).toEqual([
      true,
      true,
      false,
      false,
    ]);
    v.maker.setKeyReach(1, "thigh_r", true); // refused
    expect(v.maker.making!.clip.keys[1].reach).toEqual(["upper_arm"]);

    v.maker.setKeyReach(1, "upper_arm_r", false); // this key's right arm lets go; the key after keeps its arms
    expect(v.maker.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm"], ["upper_arm_l"], ["upper_arm"]]);
    expect(v.maker.keyReach(1)).toEqual(["upper_arm_l"]);
    expect(v.figure.own.reach).toEqual(["upper_arm_l"]); // the key's own pose follows
    expect(v.maker.madeProblem).toBe("");
    const palm = (f: number) => {
      const { rotations, rootTranslation } = v.maker.made!.frames;
      return anchorAt(v, "flat_palm_l", rotations[f], rootTranslation[f]);
    };
    expect(palm(36).distanceTo(palm(0))).toBeLessThan(1e-3); // the left hand stays on its pin through the key
    v.maker.setKeyReach(1, "upper_arm_l", false);
    expect(v.maker.making!.clip.keys[1].reach).toEqual([]);
    v.maker.setKeyReach(1, "upper_arm_l", true);
    v.maker.setKeyReach(1, "upper_arm_r", true);
    expect(v.maker.making!.clip.keys[1].reach).toEqual(["upper_arm"]);
  });

  // The pike held on both palms and both balls; the key at 1.2 s lets go of some of them.
  const HELD = ["flat_palm_r", "flat_palm_l", "ball_r", "ball_l"];
  const holding = (v: Viewer) => v.maker.made!.frames.holds.map((h) => [h.time, Object.keys(h.hold)]);

  it("lets a key go of what it holds, and says why it cannot let go of the rest", () => {
    const { v } = posed();
    pike(v);
    expect([0, 1, 2].map((k) => v.maker.keyHeld(k))).toEqual(Array(3).fill(HELD));
    expect(v.maker.keyLetGo(1)).toEqual([]);
    // the format's errors, said before the clip fails
    expect(v.maker.setKeyLetGo(2, "ball_r", true)).toEqual({ no: "last" });
    expect(v.maker.setKeyLetGo(1, "heel_r", true)).toEqual({ no: "notHeld" });
    expect(v.maker.making!.clip.keys[1]).not.toHaveProperty("letGo");
    expect(v.maker.madeProblem).toBe("");
    // a clip that holds nothing: known, so nothing is offered and nothing can be let go
    const free = posed().v;
    free.selectPose("stand");
    free.maker.makeClip();
    free.maker.addKey(0);
    free.maker.addKey(1);
    expect([free.maker.keyHeld(0), free.maker.keyHeld(1)]).toEqual([[], []]);
    expect(free.maker.setKeyLetGo(0, "ball_r", true)).toEqual({ no: "notHeld" });

    expect(v.maker.setKeyLetGo(1, "ball_r", true)).toBeNull();
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.maker.keyLetGo(1)).toEqual(["ball_r"]);
    expect(v.maker.madeProblem).toBe("");
    // the key's frame is placed without it and the hold goes on without it; the key after takes it again
    expect(holding(v)).toEqual([
      [0, HELD],
      [1.2, ["flat_palm_r", "flat_palm_l", "ball_l"]],
      [2.4, HELD],
    ]);
    expect(v.maker.keyHeld(1)).toEqual(HELD); // what the key holds is still offered, to take back
    expect(v.maker.setKeyLetGo(1, "ball_r", true)).toBeNull(); // already so: nothing changes

    // both feet are one name, and a palm
    expect(v.maker.setKeyLetGo(1, "ball_l", true)).toBeNull();
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["ball"]);
    expect(v.maker.keyLetGo(1)).toEqual(["ball_r", "ball_l"]);
    expect(v.maker.setKeyLetGo(1, "flat_palm_r", true)).toBeNull();
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["flat_palm_r", "ball"]);
    expect(holding(v)[1]).toEqual([1.2, ["flat_palm_l"]]);
    // all it holds: the figure flies from the key's frame until the key after takes a hold (ADR 37)
    expect(v.maker.setKeyLetGo(1, "flat_palm_l", true)).toBeNull();
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["flat_palm", "ball"]);
    expect(v.maker.madeProblem).toBe("");
    expect(holding(v)[1]).toEqual([1.2, []]);
    // the first key may let go too
    expect(v.maker.setKeyLetGo(0, "ball_r", true)).toBeNull();
    expect(v.maker.making!.clip.keys[0].letGo).toEqual(["ball_r"]);
    expect(holding(v)[0]).toEqual([0, HELD]);
    expect(v.maker.setKeyLetGo(0, "ball_r", false)).toBeNull();

    // held again: the last one leaves no `letGo` at the key
    for (const anchor of ["flat_palm_r", "flat_palm_l", "ball_l", "ball_r"])
      expect(v.maker.setKeyLetGo(1, anchor, false)).toBeNull();
    expect(v.maker.making!.clip.keys[1]).not.toHaveProperty("letGo");
    expect(v.maker.madeProblem).toBe("");
    expect(holding(v)).toEqual([[0, HELD]]); // the same hold from the first key to the last
  });

  it("refuses a letting go that the clip cannot be played with, as the runtime says", () => {
    const { v } = posed();
    pike(v);
    const state = JSON.parse(v.stateText()) as DebugState;
    // the last key comes down on pins alone: nothing places a figure that flies there (ADR 37)
    state.making!.clip.keys[2].hold = { flat_palm: { pin: true }, ball: { pin: true } };
    const other = posed().v;
    other.setState(state);
    expect(other.maker.madeProblem).toBe("");
    for (const anchor of ["flat_palm_r", "flat_palm_l", "ball_r"])
      expect(other.maker.setKeyLetGo(1, anchor, true)).toBeNull();
    const refused = other.maker.setKeyLetGo(1, "ball_l", true);
    expect(refused?.no).toBe("cannot");
    expect(refused?.reason).toMatch(/comes down on pins alone/);
    expect(other.maker.making!.clip.keys[1].letGo).toEqual(["flat_palm", "ball_r"]); // as it was
    expect(other.maker.madeProblem).toBe("");
  });

  it("keeps what a key lets go of through undo, a pose put back, saving, opening and a state", () => {
    const { v } = posed();
    pike(v);
    v.maker.goToKey(1);
    v.maker.setKeyLetGo(1, "ball_r", true);
    // the own pose at the key holds all the key holds, so that putting it back keeps the key valid
    expect(v.figure.own.holds!.map((h) => h.anchor.name).sort()).toEqual([...HELD].sort());
    v.maker.putBack();
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.maker.making!.clip.keys[1].hold).toEqual({ flat_palm: { prop: "floor" }, ball: { prop: "floor" } });
    expect(v.maker.madeProblem).toBe("");

    const saved = v.figure.motion.saveFile();
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { letGo?: string[] }) => k.letGo)).toEqual([
      undefined,
      ["ball_r"],
      undefined,
    ]);
    const other = posed().v;
    other.figure.motion.openFile(saved.text, saved.name);
    const again = other.figure.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.maker.made!.frames.rotations);
    expect(again.holds).toEqual(v.maker.made!.holds);
    other.maker.makeClip("file/my_clip");
    expect(other.maker.keyLetGo(1)).toEqual(["ball_r"]);
    expect(other.maker.keyHeld(1)).toEqual(HELD);

    const state = JSON.parse(v.stateText()) as DebugState;
    const third = posed().v;
    third.setState(state);
    expect(third.maker.keyLetGo(1)).toEqual(["ball_r"]);
    expect(third.maker.made!.frames.holds).toEqual(v.maker.made!.frames.holds);

    expect(v.undo()).toBe(true); // the pose put back
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.undo()).toBe(true); // letting go
    expect(v.maker.making!.clip.keys[1]).not.toHaveProperty("letGo");
    expect(v.maker.keyLetGo(1)).toEqual([]);
    expect(v.redo()).toBe(true);
    expect(v.maker.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.maker.keyLetGo(1)).toEqual(["ball_r"]);
  });

  it("does not know what a key holds while the clip cannot be played, and still lets what is let go be held again", () => {
    const { v } = posed();
    pike(v);
    const state = JSON.parse(v.stateText()) as DebugState;
    state.making!.clip.keys[0].letGo = ["heel"]; // the pike holds no heel
    const other = posed().v;
    other.setState(state);
    expect(other.maker.madeProblem).toMatch(/lets go of heel_r, which it does not hold/);
    expect([other.maker.keyHeld(0), other.maker.keyLetGo(0)]).toEqual([null, ["heel_r", "heel_l"]]);
    expect(other.maker.setKeyLetGo(0, "ball_r", true)).toEqual({ no: "unknown" });
    expect(other.maker.setKeyLetGo(0, "heel_r", false)).toBeNull();
    expect(other.maker.making!.clip.keys[0].letGo).toEqual(["heel_l"]);
    expect(other.maker.setKeyLetGo(0, "heel_l", false)).toBeNull();
    expect(other.maker.madeProblem).toBe("");
    expect(other.maker.keyHeld(0)).toEqual(HELD);
  });

  it("keeps the key after as it was where it wrote no reach of its own", () => {
    const { v } = posed();
    const file = {
      poses: { pressed: { base: "pike", angles: { forearm: { flexion: 2 } } } },
      clips: {
        press: {
          keys: [
            { time: 0, pose: "pike" },
            { time: 1, pose: "pressed" },
            { time: 2, pose: "pike" },
          ],
        },
      },
    };
    v.figure.motion.openFile(JSON.stringify(file), "press.json");
    v.maker.makeClip("file/press"); // its keys take their poses' reach
    v.maker.goToKey(0);
    expect(v.maker.keyReach(0)).toEqual(["upper_arm_r", "upper_arm_l"]);
    v.maker.setKeyReach(0, "upper_arm_r", false);
    // the first key's reach applies from there on: the key after is written as it was, the one after that follows it
    expect(v.maker.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm_l"], ["upper_arm"], undefined]);
    expect(v.maker.madeProblem).toBe("");
    expect(v.maker.keyReach(2)).toEqual(["upper_arm_r", "upper_arm_l"]);
  });

  it("plays a clip whose hand is held by a place of the file's own", () => {
    const { v } = posed();
    const hold = { own_spot_r: { prop: "floor" }, flat_palm_l: { prop: "floor" }, ball: { prop: "floor" } };
    const file = {
      anchors: { own_spot: { joint: "hand", at: m.anchors.flat_palm_r.offset, region: ["hand"] } },
      poses: { on_spot: { base: "pike", hold } },
      clips: {
        held: {
          keys: [
            { time: 0, pose: "on_spot" },
            { time: 1, pose: "on_spot" },
          ],
        },
      },
    };
    v.figure.motion.openFile(JSON.stringify(file), "held.json");
    v.maker.makeClip("file/held");
    expect(v.maker.madeProblem).toBe("");
    expect(Object.keys(v.maker.made!.holds![0].hold)).toContain("own_spot_r");
  });

  it("goes to a key: its pose as the own pose, kept by its holds where the clip has them, and puts it back", () => {
    const { v } = posed();
    squat(v);
    v.maker.goToKey(2);
    expect(v.maker.key).toBe(2);
    expect(v.figure.own.angles!.upper_arm_r.flexion).toBe(100);
    expect(v.figure.own.holds!.map((h) => [h.anchor.name, h.target.kind, h.target.prop])).toEqual(
      FEET.map((anchor) => [anchor, "point", undefined]),
    );
    expect(v.figure.own.reach).toEqual(["thigh_r", "thigh_l"]);
    // the key stops on a frame: the own pose is that frame
    const frame = Math.round(1.6 * 30);
    const shown = v.figure.rig.solve(v.figure.own.angles!);
    const [q, root] = [v.maker.made!.frames.rotations[frame], v.maker.made!.frames.rootTranslation[frame]];
    expect(Math.max(...v.figure.rig.joints.map((j) => degrees(shown[j.index], q[j.index])))).toBeLessThan(0.02);
    expect(Math.hypot(...v.figure.own.rootTranslation.map((x, i) => x - root[i]))).toBeLessThan(1e-3);

    const feet = FEET.map((anchor) => anchorAt(v, anchor, shown, v.figure.own.rootTranslation));
    v.setTab("joints");
    v.figure.own.setAngle("upper_arm_r", "flexion", 60);
    v.maker.putBack();
    expect(v.maker.making!.poses.my_clip_3.angles!.upper_arm_r.flexion).toBe(60); // both keys that name it
    expect(v.maker.making!.clip.keys[2].hold).toEqual({ heel: { pin: true }, ball: { pin: true } });
    const after = v.figure.rig.solve(v.maker.making!.poses.my_clip_3.angles!);
    expect(
      degrees(after[v.figure.rig.index.get("upper_arm_r")!], shown[v.figure.rig.index.get("upper_arm_r")!]),
    ).toBeGreaterThan(30);
    // the feet stayed on their pins, and the clip has them there
    const now = v.maker.made!.frames;
    FEET.forEach((anchor, i) =>
      expect(anchorAt(v, anchor, now.rotations[frame], now.rootTranslation[frame]).distanceTo(feet[i])).toBeLessThan(
        1e-3,
      ),
    );
    // a pose of the examples is never changed: the key gets a pose made for it
    v.maker.makeClip("squat");
    v.maker.goToKey(2);
    v.figure.own.setAngle("spine_02", "flexion", 12);
    v.maker.putBack();
    expect(v.maker.making!.clip.keys[2].pose).toBe("squat_1");
    expect(v.maker.making!.clip.keys[3].pose).toBe("squat_bottom");
  });

  it("changes a key's time, moves and removes keys, and says why a clip cannot be played", () => {
    const { v } = posed();
    squat(v);
    v.maker.goToKey(3);
    v.maker.setKeyTime(3, 2.5);
    expect(v.maker.making!.clip.keys.map((k) => k.time)).toEqual([0, 0.8, 1.6, 2.5, 2.7, 3.2]);
    v.maker.setKeyTime(3, 1.6); // another key is there
    expect(v.maker.making!.clip.keys[3].time).toBe(2.5);
    v.maker.setKeyTime(1, 2.8); // past two others: in its place in time
    expect(v.maker.making!.clip.keys.map((k) => [k.time, k.pose])).toEqual([
      [0, "my_clip_2"],
      [1.6, "my_clip_3"],
      [2.5, "my_clip_3"],
      [2.7, "my_clip_1"],
      [2.8, "my_clip_1"],
      [3.2, "my_clip_2"],
    ]);
    expect(v.maker.key).toBe(2); // the chosen key followed
    v.maker.moveKey(2, -1);
    expect([v.maker.making!.clip.keys[1].time, v.maker.key]).toEqual([1.6, 1]);
    v.maker.removeKey(0);
    expect(v.maker.made).toBeNull();
    expect(v.maker.madeProblem).toMatch(/the keys begin at 0 s/);
    expect(v.figure.motion.savable).toBe(false);
    expect(Object.keys(v.figure.clips)).not.toContain("making/my_clip");

    v.maker.makeClip();
    v.figure.own.start({ upper_arm_r: { flexion: 40 } }, v.figure.own.rootTranslation, { place: true });
    v.maker.addKey(0);
    v.selectPose("plank");
    v.maker.addKey(1);
    expect(v.maker.madeProblem).toMatch(/a clip with holds needs one from its first key on/);
  });

  it("puts the clip and its poses on a setup, and the first key on the equipment on stage", () => {
    const { v } = posed();
    v.selectPose("chin_up_hang");
    v.maker.makeClip();
    v.maker.addKey(0);
    expect([v.maker.making!.clip.setup, v.maker.making!.poses.my_clip_1.setup]).toEqual(["pullup_bar", "pullup_bar"]);
    expect(v.maker.making!.clip.keys[0].hold).toEqual({ palm: { prop: "bar" } });
    v.maker.addKey(1);
    expect(v.maker.made!.setup).toBe("pullup_bar");
    v.maker.setClipSetup(null);
    expect([v.maker.making!.clip.setup, v.maker.making!.poses.my_clip_1.setup]).toEqual([undefined, undefined]);
    expect(v.maker.madeProblem).toMatch(/no prop bar/);
    expect(v.figure.setup).toBeNull();
    expect(v.figure.own.holds).toBeNull(); // the own pose let go of the bar, which is gone
  });

  it("shows the equipment chosen for it at once, under an own pose", () => {
    const { v, view } = posed();
    v.maker.makeClip();
    v.figure.takeOver();
    v.render();
    v.maker.setClipSetup("pullup_bar");
    expect([v.figure.setups.get("pullup_bar")!.visible, view.state.dirty]).toEqual([true, true]);
  });

  it("saves the clip and its poses into the file, which opens again with the same clip", async () => {
    const { v } = posed();
    squat(v);
    const saved = v.figure.motion.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    const file = JSON.parse(saved.text) as MotionFile;
    expect(Object.keys(file.poses!)).toEqual(Object.keys(v.maker.making!.poses));
    expect(file.clips!.my_clip).toEqual(v.maker.making!.clip);
    expect(v.figure.opened!.name).toBe("my_clip.motion.json");
    expect(v.figure.opened!.clips[0].frames.rootTranslation).toEqual(v.maker.made!.frames.rootTranslation);
    expect(v.maker.making).not.toBeNull(); // still making it
    await expect(saved.text).toMatchFileSnapshot("../../../tests/data/viewer-clip.motion.json");

    const other = posed().v;
    other.figure.motion.openFile(saved.text, saved.name);
    const again = other.figure.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.maker.made!.frames.rotations);
    expect(again.holds).toEqual(v.maker.made!.holds);
    // an own pose is not saved while a clip is made, and a file of its own takes the clip's name
    v.maker.goToKey(1);
    v.figure.own.setAngle("spine_02", "flexion", 5);
    expect(Object.keys(JSON.parse(v.figure.motion.saveFile().text).poses)).toEqual(Object.keys(file.poses!));
  });

  it("saves a clip whose arms reach, one key with the right arm let go, which opens again with the same clip", async () => {
    const { v } = posed();
    pike(v);
    v.maker.goToKey(1);
    v.maker.setKeyReach(1, "upper_arm_r", false);
    const saved = v.figure.motion.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { reach: string[] }) => k.reach)).toEqual([
      ["upper_arm"],
      ["upper_arm_l"],
      ["upper_arm"],
    ]);
    await expect(saved.text).toMatchFileSnapshot("../../../tests/data/viewer-arms.motion.json");
    const other = posed().v;
    other.figure.motion.openFile(saved.text, saved.name);
    const again = other.figure.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.maker.made!.frames.rotations);
    expect(again.holds).toEqual(v.maker.made!.holds);
    expect(again.frames.reach).toEqual(v.maker.made!.frames.reach);
  });

  it("saves a clip whose right hand is let go at a key, lifted and set down again, which opens again with the same clip", async () => {
    const { v } = posed();
    pike(v);
    v.maker.goToKey(1);
    expect(v.maker.setKeyLetGo(1, "flat_palm_r", true)).toBeNull(); // from the frame of the key at 1.2 s on
    // the hand comes off the floor: the own pose at that key holds all the key holds; it lets go of the right palm
    // and bends the elbow, and goes in as a key at 1.8 s; the key at 2.4 s holds the palm on the floor again
    v.figure.setHold("flat_palm_r", null);
    v.setTab("joints");
    v.figure.own.setAngle("forearm_r", "flexion", 40);
    v.setTab("moves");
    v.maker.addKey(1.8);
    expect(v.maker.madeProblem).toBe("");
    expect(v.maker.making!.clip.keys.map((k) => [k.time, k.letGo])).toEqual([
      [0, undefined],
      [1.2, ["flat_palm_r"]],
      [1.8, undefined],
      [2.4, undefined],
    ]);
    expect(v.maker.making!.clip.keys[2].hold).toEqual({ flat_palm_l: { prop: "floor" }, ball: { prop: "floor" } });
    const height = (time: number) => {
      const { rotations, rootTranslation } = v.maker.made!.frames;
      const f = Math.round(time * 30);
      return anchorAt(v, "flat_palm_r", rotations[f], rootTranslation[f]).y;
    };
    expect(height(1.8)).toBeGreaterThan(0.1); // the hand is up
    expect(Math.abs(height(0)) + Math.abs(height(2.4))).toBeLessThan(1e-3); // and on the floor where the clip begins and ends

    const saved = v.figure.motion.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { letGo?: string[] }) => k.letGo)).toEqual([
      undefined,
      ["flat_palm_r"],
      undefined,
      undefined,
    ]);
    await expect(saved.text).toMatchFileSnapshot("../../../tests/data/viewer-letgo.motion.json");
    const other = posed().v;
    other.figure.motion.openFile(saved.text, saved.name);
    const again = other.figure.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.maker.made!.frames.rotations);
    expect(again.holds).toEqual(v.maker.made!.holds);
    expect(again.frames.reach).toEqual(v.maker.made!.frames.reach);
  });

  it("goes on with a clip of the file or the examples, shown on as made, and back to the file's when it ends", async () => {
    const { v, figures } = posed();
    v.maker.makeClip("squat");
    expect(v.maker.making!.clip).toBe(examples!.clips!.squat);
    expect(v.figure.clips["making/squat"]).toBe(v.maker.made);
    expect(v.figure.clips.squat).toBe(v.figure.meta.clips.find((c) => c.name === "squat")); // the example stays in its list
    expect(v.maker.made!.holds).toEqual(m.clips.find((c) => c.name === "squat")!.holds);
    const sink = {
      poses: { low: { base: "squat_bottom", angles: { spine: { flexion: 3 } } } },
      clips: {
        sink: {
          keys: [
            { time: 0, pose: "squat_stand" },
            { time: 1, pose: "low" },
          ],
        },
      },
    };
    v.figure.motion.openFile(JSON.stringify(sink), "mine.json");
    await v.selectClip("file/sink");
    v.maker.makeClip("file/sink");
    expect(v.figure.clip).toBe("making/sink"); // shown on, as made
    expect(v.figure.motion.origins[0].clips).toEqual([]); // the file's gives way in its list: saving replaces it
    v.maker.setKeyTime(1, 1.5);
    expect(v.figure.clips["making/sink"].duration).toBe(1.5);
    expect(figures.full.clips.get("making/sink")!.duration).toBeCloseTo(1.5, 6);
    v.maker.endClip();
    expect([v.maker.making, v.maker.made, v.maker.key]).toEqual([null, null, null]);
    expect(Object.keys(v.figure.clips)).toEqual(["file/sink", ...m.clips.map((c) => c.name)]);
    expect(figures.full.clips.get("file/sink")!.duration).toBeCloseTo(1, 6); // the file's as it was
    expect(v.figure.clip).toBe("file/sink");
  });

  it("makes a new clip's poses its own, and keeps the name of another clip of the file", () => {
    const { v } = posed();
    pike(v);
    v.figure.motion.saveFile();
    v.maker.goToKey(0);
    v.maker.makeClip(); // the pose of my_clip's key is not this clip's
    v.maker.addKey(0);
    expect(v.maker.making!.name).toBe("my_clip_2");
    expect(v.maker.making!.clip.keys[0].pose).toBe("my_clip_2_1");
    expect(Object.keys(v.maker.making!.poses)).toEqual(["my_clip_2_1"]);
    v.maker.renameClip("my_clip"); // the file's other clip
    v.maker.renameClip("Not a name");
    expect(v.maker.making!.name).toBe("my_clip_2");
    v.maker.renameClip("stretch");
    expect(v.maker.making!.name).toBe("stretch");
  });

  it("has its Loops switch, undo and redo of it too, change how it plays where it is shown", () => {
    const { v } = posed();
    v.selectPose("stand");
    v.maker.makeClip();
    v.maker.addKey(0);
    v.maker.addKey(1);
    void v.selectClip(v.maker.madeKey);
    expect(v.loop).toBe(false);
    v.maker.setClipLoop(true);
    expect(v.loop).toBe(true);
    v.undo();
    expect([v.maker.making!.clip.loop ?? false, v.loop]).toEqual([false, false]);
    v.redo();
    expect([v.maker.making!.clip.loop, v.loop]).toEqual([true, true]);

    void v.selectClip("turn"); // another clip: its loop is its own
    v.loop = true;
    v.maker.setClipLoop(false);
    expect(v.loop).toBe(true);
    v.loop = false;
    v.undo();
    expect([v.maker.making!.clip.loop, v.loop]).toEqual([true, false]);
  });

  it("records the clip being made, and a state rebuilds it", () => {
    const { v } = posed();
    pike(v);
    v.maker.goToKey(2);
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.making).toEqual({ ...v.maker.making, key: 2 });

    const other = posed().v;
    other.setState(state);
    expect(other.maker.making).toEqual(v.maker.making);
    expect(other.maker.key).toBe(2);
    expect(other.maker.made!.frames.rootTranslation).toEqual(v.maker.made!.frames.rootTranslation);
    expect(JSON.parse(other.stateText())).toEqual(rebuilt(state));
    other.setState({ ...state, making: null, clip: null, pose: "stand" });
    expect(other.maker.making).toBeNull();
  });
});
