import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { DebugState } from "../debug";
import type { MotionFile, Vec3 } from "../engine/meta";
import type { Viewer } from "../state.svelte";
import { bone, examples, meta, stubBrowser, surfaces, viewer } from "./harness";

stubBrowser();

// ---- clips made in the viewer, from own poses as keys

// each clip is played anew after every change: under load these take seconds
describe.skipIf(!meta || !examples || !surfaces)("clips made in the viewer", { timeout: 120000 }, () => {
  const m = meta!;
  const setups = () => new Map(Object.keys(m.setups).map((name) => [name, new THREE.Group()]));
  const posed = () => viewer(m, "full", setups(), { motion: examples!, surface: (name) => surfaces![name] });
  const FEET = ["heel_r", "heel_l", "ball_r", "ball_l"];
  const anchorAt = (v: Viewer, anchor: string, q: THREE.Quaternion[], root: Vec3) =>
    v.placer.at(v.placer.anchors.get(anchor)!, v.rig.world(q, root));
  const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));

  // A squat made from own poses: standing with the knees a little bent, held on the floor with the legs reaching; the
  // examples' half squat passed on the way down and up, as their squat passes it to stay over the feet; the bottom with
  // the arms raised and the feet pinned, held there; standing again. (Knees that reach within a degree of straight are
  // DESIGN §26's known limit.)
  function squat(v: Viewer) {
    v.makeClip("squat");
    v.goToKey(1); // the examples' half squat as the own pose
    v.makeClip();
    v.addKey(0.8);
    v.selectPose("squat_stand");
    v.setTab("joints");
    v.setAngle("shin_r", "flexion", 6);
    v.setAngle("shin_l", "flexion", 6);
    v.setTab("moves");
    v.addKey(0);
    v.selectPose("squat_bottom");
    v.setTab("joints");
    v.setAngle("upper_arm_r", "flexion", 100);
    v.setAngle("upper_arm_l", "flexion", 100);
    for (const anchor of FEET) v.setHold(anchor, "pin");
    v.setTab("moves");
    v.addKey(1.6);
    v.setKeyPass(1, true);
    v.goToKey(2);
    v.addKey(2.2); // unchanged: the same pose
    v.goToKey(0);
    v.addKey(3.2);
    v.goToKey(1);
    v.addKey(2.7);
    v.setKeyPass(4, true);
    v.setClipLoop(true);
  }

  it("makes a clip of own poses as keys, with their holds, pins and legs that reach, and plays it", () => {
    const { v, figures } = posed();
    squat(v);
    const made = v.making!;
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

    expect(v.madeProblem).toBe("");
    const clip = v.made!;
    expect([clip.name, clip.duration, clip.loop, clip.frames.times.length]).toEqual(["my_clip", 3.2, true, 97]);
    expect([v.madeKey, Object.keys(v.clips)[0]]).toEqual(["making/my_clip", "making/my_clip"]);
    expect(v.clips["making/my_clip"]).toBe(clip);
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
    v.addKey(1.3);
    expect(v.making!.clip.keys[2]).toEqual({
      time: 1.3,
      pose: "my_clip_4",
      hold: { heel: { prop: "floor" }, ball: { prop: "floor" } },
      reach: ["thigh"],
    });
  });

  // A pike push-up made from own poses: the pike with both arms reaching, the elbows bent a little, the pike again.
  function pike(v: Viewer) {
    v.selectPose("pike");
    v.makeClip();
    v.addKey(0);
    v.setTab("joints");
    for (const side of ["_r", "_l"])
      v.setAngle("forearm" + side, "flexion", (v.angles!["forearm" + side]?.flexion ?? 0) + 2);
    v.setTab("moves");
    v.addKey(1.2);
    v.goToKey(0);
    v.addKey(2.4);
    v.setClipLoop(true);
  }

  it("switches the limbs that reach of a key, open where the clip holds their places there", () => {
    const { v } = posed();
    pike(v);
    expect(v.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm"], ["upper_arm"], ["upper_arm"]]);
    expect(v.madeProblem).toBe("");
    v.goToKey(1);
    expect([0, 1, 2].map((k) => v.keyReach(k))).toEqual(Array(3).fill(["upper_arm_r", "upper_arm_l"]));
    // the arms' hands are held (one anchor each), the legs' heels are not
    expect(["upper_arm_r", "upper_arm_l", "thigh_r", "thigh_l"].map((joint) => v.canKeyReach(1, joint))).toEqual([
      true,
      true,
      false,
      false,
    ]);
    v.setKeyReach(1, "thigh_r", true); // refused
    expect(v.making!.clip.keys[1].reach).toEqual(["upper_arm"]);

    v.setKeyReach(1, "upper_arm_r", false); // this key's right arm lets go; the key after keeps its arms
    expect(v.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm"], ["upper_arm_l"], ["upper_arm"]]);
    expect(v.keyReach(1)).toEqual(["upper_arm_l"]);
    expect(v.reach).toEqual(["upper_arm_l"]); // the key's own pose follows
    expect(v.madeProblem).toBe("");
    const palm = (f: number) => {
      const { rotations, rootTranslation } = v.made!.frames;
      return anchorAt(v, "flat_palm_l", rotations[f], rootTranslation[f]);
    };
    expect(palm(36).distanceTo(palm(0))).toBeLessThan(1e-3); // the left hand stays on its pin through the key
    v.setKeyReach(1, "upper_arm_l", false);
    expect(v.making!.clip.keys[1].reach).toEqual([]);
    v.setKeyReach(1, "upper_arm_l", true);
    v.setKeyReach(1, "upper_arm_r", true);
    expect(v.making!.clip.keys[1].reach).toEqual(["upper_arm"]);
  });

  // The pike held on both palms and both balls; the key at 1.2 s lets go of some of them.
  const HELD = ["flat_palm_r", "flat_palm_l", "ball_r", "ball_l"];
  const holding = (v: Viewer) => v.made!.frames.holds.map((h) => [h.time, Object.keys(h.hold)]);

  it("lets a key go of what it holds, and says why it cannot let go of the rest", () => {
    const { v } = posed();
    pike(v);
    expect([0, 1, 2].map((k) => v.keyHeld(k))).toEqual(Array(3).fill(HELD));
    expect(v.keyLetGo(1)).toEqual([]);
    // the format's errors, said before the clip fails
    expect(v.setKeyLetGo(2, "ball_r", true)).toEqual({ no: "last" });
    expect(v.setKeyLetGo(1, "heel_r", true)).toEqual({ no: "notHeld" });
    expect(v.making!.clip.keys[1]).not.toHaveProperty("letGo");
    expect(v.madeProblem).toBe("");
    // a clip that holds nothing: known, so nothing is offered and nothing can be let go
    const free = posed().v;
    free.selectPose("stand");
    free.makeClip();
    free.addKey(0);
    free.addKey(1);
    expect([free.keyHeld(0), free.keyHeld(1)]).toEqual([[], []]);
    expect(free.setKeyLetGo(0, "ball_r", true)).toEqual({ no: "notHeld" });

    expect(v.setKeyLetGo(1, "ball_r", true)).toBeNull();
    expect(v.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.keyLetGo(1)).toEqual(["ball_r"]);
    expect(v.madeProblem).toBe("");
    // the key's frame is placed without it and the hold goes on without it; the key after takes it again
    expect(holding(v)).toEqual([
      [0, HELD],
      [1.2, ["flat_palm_r", "flat_palm_l", "ball_l"]],
      [2.4, HELD],
    ]);
    expect(v.keyHeld(1)).toEqual(HELD); // what the key holds is still offered, to take back
    expect(v.setKeyLetGo(1, "ball_r", true)).toBeNull(); // already so: nothing changes

    // both feet are one name, and a palm
    expect(v.setKeyLetGo(1, "ball_l", true)).toBeNull();
    expect(v.making!.clip.keys[1].letGo).toEqual(["ball"]);
    expect(v.keyLetGo(1)).toEqual(["ball_r", "ball_l"]);
    expect(v.setKeyLetGo(1, "flat_palm_r", true)).toBeNull();
    expect(v.making!.clip.keys[1].letGo).toEqual(["flat_palm_r", "ball"]);
    expect(holding(v)[1]).toEqual([1.2, ["flat_palm_l"]]);
    // all it holds: the figure flies from the key's frame until the key after takes a hold (DESIGN §37)
    expect(v.setKeyLetGo(1, "flat_palm_l", true)).toBeNull();
    expect(v.making!.clip.keys[1].letGo).toEqual(["flat_palm", "ball"]);
    expect(v.madeProblem).toBe("");
    expect(holding(v)[1]).toEqual([1.2, []]);
    // the first key may let go too
    expect(v.setKeyLetGo(0, "ball_r", true)).toBeNull();
    expect(v.making!.clip.keys[0].letGo).toEqual(["ball_r"]);
    expect(holding(v)[0]).toEqual([0, HELD]);
    expect(v.setKeyLetGo(0, "ball_r", false)).toBeNull();

    // held again: the last one leaves no `letGo` at the key
    for (const anchor of ["flat_palm_r", "flat_palm_l", "ball_l", "ball_r"])
      expect(v.setKeyLetGo(1, anchor, false)).toBeNull();
    expect(v.making!.clip.keys[1]).not.toHaveProperty("letGo");
    expect(v.madeProblem).toBe("");
    expect(holding(v)).toEqual([[0, HELD]]); // the same hold from the first key to the last
  });

  it("refuses a letting go that the clip cannot be played with, as the runtime says", () => {
    const { v } = posed();
    pike(v);
    const state = JSON.parse(v.stateText()) as DebugState;
    // the last key comes down on pins alone: nothing places a figure that flies there (DESIGN §37)
    state.making!.clip.keys[2].hold = { flat_palm: { pin: true }, ball: { pin: true } };
    const other = posed().v;
    other.setState(state);
    expect(other.madeProblem).toBe("");
    for (const anchor of ["flat_palm_r", "flat_palm_l", "ball_r"])
      expect(other.setKeyLetGo(1, anchor, true)).toBeNull();
    const refused = other.setKeyLetGo(1, "ball_l", true);
    expect(refused?.no).toBe("cannot");
    expect(refused?.reason).toMatch(/comes down on pins alone/);
    expect(other.making!.clip.keys[1].letGo).toEqual(["flat_palm", "ball_r"]); // as it was
    expect(other.madeProblem).toBe("");
  });

  it("keeps what a key lets go of through undo, a pose put back, saving, opening and a state", () => {
    const { v } = posed();
    pike(v);
    v.goToKey(1);
    v.setKeyLetGo(1, "ball_r", true);
    // the own pose at the key holds all the key holds, so that putting it back keeps the key valid
    expect(v.holds!.map((h) => h.anchor.name).sort()).toEqual([...HELD].sort());
    v.putBack();
    expect(v.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.making!.clip.keys[1].hold).toEqual({ flat_palm: { prop: "floor" }, ball: { prop: "floor" } });
    expect(v.madeProblem).toBe("");

    const saved = v.saveFile();
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { letGo?: string[] }) => k.letGo)).toEqual([
      undefined,
      ["ball_r"],
      undefined,
    ]);
    const other = posed().v;
    other.openFile(saved.text, saved.name);
    const again = other.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.made!.frames.rotations);
    expect(again.holds).toEqual(v.made!.holds);
    other.makeClip("file/my_clip");
    expect(other.keyLetGo(1)).toEqual(["ball_r"]);
    expect(other.keyHeld(1)).toEqual(HELD);

    const state = JSON.parse(v.stateText()) as DebugState;
    const third = posed().v;
    third.setState(state);
    expect(third.keyLetGo(1)).toEqual(["ball_r"]);
    expect(third.made!.frames.holds).toEqual(v.made!.frames.holds);

    expect(v.undo()).toBe(true); // the pose put back
    expect(v.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.undo()).toBe(true); // letting go
    expect(v.making!.clip.keys[1]).not.toHaveProperty("letGo");
    expect(v.keyLetGo(1)).toEqual([]);
    expect(v.redo()).toBe(true);
    expect(v.making!.clip.keys[1].letGo).toEqual(["ball_r"]);
    expect(v.keyLetGo(1)).toEqual(["ball_r"]);
  });

  it("does not know what a key holds while the clip cannot be played, and still lets what is let go be held again", () => {
    const { v } = posed();
    pike(v);
    const state = JSON.parse(v.stateText()) as DebugState;
    state.making!.clip.keys[0].letGo = ["heel"]; // the pike holds no heel
    const other = posed().v;
    other.setState(state);
    expect(other.madeProblem).toMatch(/lets go of heel_r, which it does not hold/);
    expect([other.keyHeld(0), other.keyLetGo(0)]).toEqual([null, ["heel_r", "heel_l"]]);
    expect(other.setKeyLetGo(0, "ball_r", true)).toEqual({ no: "unknown" });
    expect(other.setKeyLetGo(0, "heel_r", false)).toBeNull();
    expect(other.making!.clip.keys[0].letGo).toEqual(["heel_l"]);
    expect(other.setKeyLetGo(0, "heel_l", false)).toBeNull();
    expect(other.madeProblem).toBe("");
    expect(other.keyHeld(0)).toEqual(HELD);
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
    v.openFile(JSON.stringify(file), "press.json");
    v.makeClip("file/press"); // its keys take their poses' reach
    v.goToKey(0);
    expect(v.keyReach(0)).toEqual(["upper_arm_r", "upper_arm_l"]);
    v.setKeyReach(0, "upper_arm_r", false);
    // the first key's reach applies from there on: the key after is written as it was, the one after that follows it
    expect(v.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm_l"], ["upper_arm"], undefined]);
    expect(v.madeProblem).toBe("");
    expect(v.keyReach(2)).toEqual(["upper_arm_r", "upper_arm_l"]);
  });

  it("goes to a key: its pose as the own pose, kept by its holds where the clip has them, and puts it back", () => {
    const { v } = posed();
    squat(v);
    v.goToKey(2);
    expect(v.key).toBe(2);
    expect(v.angles!.upper_arm_r.flexion).toBe(100);
    expect(v.holds!.map((h) => [h.anchor.name, h.target.kind, h.target.prop])).toEqual(
      FEET.map((anchor) => [anchor, "point", undefined]),
    );
    expect(v.reach).toEqual(["thigh_r", "thigh_l"]);
    // the key stops on a frame: the own pose is that frame
    const frame = Math.round(1.6 * 30);
    const shown = v.rig.solve(v.angles!);
    const [q, root] = [v.made!.frames.rotations[frame], v.made!.frames.rootTranslation[frame]];
    expect(Math.max(...v.rig.joints.map((j) => degrees(shown[j.index], q[j.index])))).toBeLessThan(0.02);
    expect(Math.hypot(...v.rootTranslation.map((x, i) => x - root[i]))).toBeLessThan(1e-3);

    const feet = FEET.map((anchor) => anchorAt(v, anchor, shown, v.rootTranslation));
    v.setTab("joints");
    v.setAngle("upper_arm_r", "flexion", 60);
    v.putBack();
    expect(v.making!.poses.my_clip_3.angles!.upper_arm_r.flexion).toBe(60); // both keys that name it
    expect(v.making!.clip.keys[2].hold).toEqual({ heel: { pin: true }, ball: { pin: true } });
    const after = v.rig.solve(v.making!.poses.my_clip_3.angles!);
    expect(degrees(after[v.rig.index.get("upper_arm_r")!], shown[v.rig.index.get("upper_arm_r")!])).toBeGreaterThan(30);
    // the feet stayed on their pins, and the clip has them there
    const now = v.made!.frames;
    FEET.forEach((anchor, i) =>
      expect(anchorAt(v, anchor, now.rotations[frame], now.rootTranslation[frame]).distanceTo(feet[i])).toBeLessThan(
        1e-3,
      ),
    );
    // a pose of the examples is never changed: the key gets a pose made for it
    v.makeClip("squat");
    v.goToKey(2);
    v.setAngle("spine_02", "flexion", 12);
    v.putBack();
    expect(v.making!.clip.keys[2].pose).toBe("squat_1");
    expect(v.making!.clip.keys[3].pose).toBe("squat_bottom");
  });

  it("changes a key's time, moves and removes keys, and says why a clip cannot be played", () => {
    const { v } = posed();
    squat(v);
    v.goToKey(3);
    v.setKeyTime(3, 2.5);
    expect(v.making!.clip.keys.map((k) => k.time)).toEqual([0, 0.8, 1.6, 2.5, 2.7, 3.2]);
    v.setKeyTime(3, 1.6); // another key is there
    expect(v.making!.clip.keys[3].time).toBe(2.5);
    v.setKeyTime(1, 2.8); // past two others: in its place in time
    expect(v.making!.clip.keys.map((k) => [k.time, k.pose])).toEqual([
      [0, "my_clip_2"],
      [1.6, "my_clip_3"],
      [2.5, "my_clip_3"],
      [2.7, "my_clip_1"],
      [2.8, "my_clip_1"],
      [3.2, "my_clip_2"],
    ]);
    expect(v.key).toBe(2); // the chosen key followed
    v.moveKey(2, -1);
    expect([v.making!.clip.keys[1].time, v.key]).toEqual([1.6, 1]);
    v.removeKey(0);
    expect(v.made).toBeNull();
    expect(v.madeProblem).toMatch(/the keys begin at 0 s/);
    expect(v.savable).toBe(false);
    expect(Object.keys(v.clips)).not.toContain("making/my_clip");

    v.makeClip();
    v.setAngles({ upper_arm_r: { flexion: 40 } });
    v.addKey(0);
    v.selectPose("plank");
    v.addKey(1);
    expect(v.madeProblem).toMatch(/a clip with holds needs one from its first key on/);
  });

  it("puts the clip and its poses on a setup, and the first key on the equipment on stage", () => {
    const { v } = posed();
    v.selectPose("chin_up_hang");
    v.makeClip();
    v.addKey(0);
    expect([v.making!.clip.setup, v.making!.poses.my_clip_1.setup]).toEqual(["pullup_bar", "pullup_bar"]);
    expect(v.making!.clip.keys[0].hold).toEqual({ palm: { prop: "bar" } });
    v.addKey(1);
    expect(v.made!.setup).toBe("pullup_bar");
    v.setClipSetup(null);
    expect([v.making!.clip.setup, v.making!.poses.my_clip_1.setup]).toEqual([undefined, undefined]);
    expect(v.madeProblem).toMatch(/no prop bar/);
    expect(v.setup).toBeNull();
    expect(v.holds).toBeNull(); // the own pose let go of the bar, which is gone
  });

  it("saves the clip and its poses into the file, which opens again with the same clip", async () => {
    const { v } = posed();
    squat(v);
    const saved = v.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    const file = JSON.parse(saved.text) as MotionFile;
    expect(Object.keys(file.poses!)).toEqual(Object.keys(v.making!.poses));
    expect(file.clips!.my_clip).toEqual(v.making!.clip);
    expect(v.opened!.name).toBe("my_clip.motion.json");
    expect(v.opened!.clips[0].frames.rootTranslation).toEqual(v.made!.frames.rootTranslation);
    expect(v.making).not.toBeNull(); // still making it
    await expect(saved.text).toMatchFileSnapshot("../../../tests/data/viewer-clip.motion.json");

    const other = posed().v;
    other.openFile(saved.text, saved.name);
    const again = other.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.made!.frames.rotations);
    expect(again.holds).toEqual(v.made!.holds);
    // an own pose is not saved while a clip is made, and a file of its own takes the clip's name
    v.goToKey(1);
    v.setAngle("spine_02", "flexion", 5);
    expect(Object.keys(JSON.parse(v.saveFile().text).poses)).toEqual(Object.keys(file.poses!));
  });

  it("saves a clip whose arms reach, one key with the right arm let go, which opens again with the same clip", async () => {
    const { v } = posed();
    pike(v);
    v.goToKey(1);
    v.setKeyReach(1, "upper_arm_r", false);
    const saved = v.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { reach: string[] }) => k.reach)).toEqual([
      ["upper_arm"],
      ["upper_arm_l"],
      ["upper_arm"],
    ]);
    await expect(saved.text).toMatchFileSnapshot("../../../tests/data/viewer-arms.motion.json");
    const other = posed().v;
    other.openFile(saved.text, saved.name);
    const again = other.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.made!.frames.rotations);
    expect(again.holds).toEqual(v.made!.holds);
    expect(again.frames.reach).toEqual(v.made!.frames.reach);
  });

  it("saves a clip whose right hand is let go at a key, lifted and set down again, which opens again with the same clip", async () => {
    const { v } = posed();
    pike(v);
    v.goToKey(1);
    expect(v.setKeyLetGo(1, "flat_palm_r", true)).toBeNull(); // from the frame of the key at 1.2 s on
    // the hand comes off the floor: the own pose at that key holds all the key holds; it lets go of the right palm
    // and bends the elbow, and goes in as a key at 1.8 s; the key at 2.4 s holds the palm on the floor again
    v.setHold("flat_palm_r", null);
    v.setTab("joints");
    v.setAngle("forearm_r", "flexion", 40);
    v.setTab("moves");
    v.addKey(1.8);
    expect(v.madeProblem).toBe("");
    expect(v.making!.clip.keys.map((k) => [k.time, k.letGo])).toEqual([
      [0, undefined],
      [1.2, ["flat_palm_r"]],
      [1.8, undefined],
      [2.4, undefined],
    ]);
    expect(v.making!.clip.keys[2].hold).toEqual({ flat_palm_l: { prop: "floor" }, ball: { prop: "floor" } });
    const height = (time: number) => {
      const { rotations, rootTranslation } = v.made!.frames;
      const f = Math.round(time * 30);
      return anchorAt(v, "flat_palm_r", rotations[f], rootTranslation[f]).y;
    };
    expect(height(1.8)).toBeGreaterThan(0.1); // the hand is up
    expect(Math.abs(height(0)) + Math.abs(height(2.4))).toBeLessThan(1e-3); // and on the floor where the clip begins and ends

    const saved = v.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { letGo?: string[] }) => k.letGo)).toEqual([
      undefined,
      ["flat_palm_r"],
      undefined,
      undefined,
    ]);
    await expect(saved.text).toMatchFileSnapshot("../../../tests/data/viewer-letgo.motion.json");
    const other = posed().v;
    other.openFile(saved.text, saved.name);
    const again = other.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.made!.frames.rotations);
    expect(again.holds).toEqual(v.made!.holds);
    expect(again.frames.reach).toEqual(v.made!.frames.reach);
  });

  it("goes on with a clip of the file or the examples, shown on as made, and back to the file's when it ends", async () => {
    const { v, figures } = posed();
    v.makeClip("squat");
    expect(v.making!.clip).toBe(examples!.clips!.squat);
    expect(v.clips["making/squat"]).toBe(v.made);
    expect(v.clips.squat).toBe(m.clips.find((c) => c.name === "squat")); // the example stays in its list
    expect(v.made!.holds).toEqual(m.clips.find((c) => c.name === "squat")!.holds);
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
    v.openFile(JSON.stringify(sink), "mine.json");
    await v.selectClip("file/sink");
    v.makeClip("file/sink");
    expect(v.clip).toBe("making/sink"); // shown on, as made
    expect(v.origins[0].clips).toEqual([]); // the file's gives way in its list: saving replaces it
    v.setKeyTime(1, 1.5);
    expect(v.clips["making/sink"].duration).toBe(1.5);
    expect(figures.full.clips.get("making/sink")!.duration).toBeCloseTo(1.5, 6);
    v.endClip();
    expect([v.making, v.made, v.key]).toEqual([null, null, null]);
    expect(Object.keys(v.clips)).toEqual(["file/sink", ...m.clips.map((c) => c.name)]);
    expect(figures.full.clips.get("file/sink")!.duration).toBeCloseTo(1, 6); // the file's as it was
    expect(v.clip).toBe("file/sink");
  });

  it("makes a new clip's poses its own, and keeps the name of another clip of the file", () => {
    const { v } = posed();
    squat(v);
    v.saveFile();
    v.goToKey(0);
    v.makeClip(); // the pose of my_clip's key is not this clip's
    v.addKey(0);
    expect(v.making!.name).toBe("my_clip_2");
    expect(v.making!.clip.keys[0].pose).toBe("my_clip_2_1");
    expect(Object.keys(v.making!.poses)).toEqual(["my_clip_2_1"]);
    v.renameClip("my_clip"); // the file's other clip
    v.renameClip("Not a name");
    expect(v.making!.name).toBe("my_clip_2");
    v.renameClip("stretch");
    expect(v.making!.name).toBe("stretch");
  });

  it("records the clip being made, and a state rebuilds it", () => {
    const { v } = posed();
    squat(v);
    v.goToKey(2);
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.making).toEqual({ ...v.making, key: 2 });

    const other = posed().v;
    other.setState(state);
    expect(other.making).toEqual(v.making);
    expect(other.key).toBe(2);
    expect(other.made!.frames.rootTranslation).toEqual(v.made!.frames.rootTranslation);
    expect(JSON.parse(other.stateText())).toEqual(state);
    other.setState({ ...state, making: null, clip: null, pose: "stand" });
    expect(other.making).toBeNull();
  });
});
