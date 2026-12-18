import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { type Skin, Holds } from "./holds";
import {
  type Making,
  keyOf,
  keyTime,
  letGoNo,
  lettingGo,
  movedKey,
  passedKey,
  putBack,
  timedKey,
  unused,
  withClip,
  withKey,
  withLetGo,
  withLoop,
  withSetup,
  withoutKey,
} from "./making";
import type { Meta, MotionFile, Quat, Vec3 } from "./meta";
import { open } from "./motionfile";
import { Rig } from "./rig";

// A clip made in the viewer as data, and a clip saved by the viewer (tests/data/viewer-clip.motion.json) played as the
// pipeline bakes it (build/verify/viewer-clip.json, which tests/test_viewer_files.py writes). Those tests skip without
// the built files.
const read = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
const meta: Meta | null = read("../../../unreleased/dist/human-muscle-rig.json");
const examples: MotionFile | null = meta?.files.motion ? read(`../../../unreleased/dist/${meta.files.motion}`) : null;
type Baked = {
  name: string;
  motion: MotionFile;
  jointNames: string[];
  clips: {
    name: string;
    frames: number;
    holds: { time: number; hold: Record<string, unknown> }[];
    rotations: Record<string, Quat[]>;
    rootTranslation: Vec3[];
  }[];
  surfaces: Record<string, Skin>;
};
// the clips the viewer's tests save: a squat with the legs reaching, a pike push-up with the arms, a pike with the right
// hand let go at a key, lifted and set down again
const FIXTURES = ["viewer-clip", "viewer-arms", "viewer-letgo"];

const DEGREES = 0.01; // as motion.test.ts
const METRES = 1e-4;

const made = (...keys: [number, string, object?][]): Making => ({
  name: "c",
  clip: { keys: keys.map(([time, pose, more]) => ({ time, pose, ...more })) },
  poses: Object.fromEntries(keys.map(([, pose]) => [pose, { angles: { shin_r: { flexion: 10 } } }])),
});
const times = (m: Making) => m.clip.keys.map((k) => [k.time, k.pose]);

describe("a clip being made", () => {
  it("keeps its keys in order of time, a key at a time taken replacing the one there", () => {
    let m = made([0, "a"], [2, "b"]);
    m = withKey(m, { time: 1, pose: "x" }, { name: "x", spec: { angles: {} } });
    expect(times(m)).toEqual([
      [0, "a"],
      [1, "x"],
      [2, "b"],
    ]);
    m = withKey(m, { time: 2, pose: "a" });
    expect(times(m)).toEqual([
      [0, "a"],
      [1, "x"],
      [2, "a"],
    ]);
    expect(Object.keys(m.poses)).toEqual(["a", "x"]); // b is named by no key any more
  });

  it("removes a key, and the pose made for it where no other key names it", () => {
    const m = made([0, "a"], [1, "b"], [2, "a"]);
    expect(Object.keys(withoutKey(m, 1).poses)).toEqual(["a"]);
    expect(Object.keys(withoutKey(m, 0).poses)).toEqual(["a", "b"]);
  });

  it("moves a key by changing places with its neighbour, the times staying", () => {
    const m = made([0, "a"], [1, "b", { pass: true, hold: { heel: { pin: true } } }], [2, "c"]);
    const moved = movedKey(m, 1, 1);
    expect(moved.clip.keys).toEqual([
      { time: 0, pose: "a" },
      { time: 1, pose: "c" },
      { time: 2, pose: "b", pass: true, hold: { heel: { pin: true } } },
    ]);
    expect(movedKey(m, 0, -1)).toBe(m);
  });

  it("changes a time to 0.01 s, in its place in time, and refuses one another key has", () => {
    const m = made([0, "a"], [1, "b"], [2, "c"]);
    const later = timedKey(m, 0, 2.5)!;
    expect([times(later.making), later.index]).toEqual([
      [
        [1, "b"],
        [2, "c"],
        [2.5, "a"],
      ],
      2,
    ]);
    expect(timedKey(m, 1, 2.004)).toBeNull();
    expect(keyTime(1.23456)).toBe(1.23);
    expect(keyTime(-1)).toBe(0);
  });

  it("marks a key passed or not, and puts another pose into a key with its hold, the time and pass staying", () => {
    let m = passedKey(made([0, "a"], [1, "b"], [2, "a"]), 1, true);
    expect(m.clip.keys[1]).toEqual({ time: 1, pose: "b", pass: true });
    expect(passedKey(m, 1, false).clip.keys[1]).toEqual({ time: 1, pose: "b" });
    m = putBack(m, 1, "n", { angles: { root: { flexion: 3 } } }, { time: 0, pose: "n", reach: ["thigh"] });
    expect(m.clip.keys[1]).toEqual({ time: 1, pose: "n", reach: ["thigh"], pass: true });
    expect(Object.keys(m.poses)).toEqual(["a", "n"]);
  });

  it("lets a key go of anchors, twins written as one name, and keeps what it lets go of when another pose goes in", () => {
    const order = ["palm_r", "palm_l", "ball_r", "ball_l", "back"];
    const anchors = new Set(order);
    const m = made([0, "a"], [1, "b"], [2, "a"]);
    const one = withLetGo(m, 1, ["ball_l", "palm_r"], order);
    expect(one.clip.keys[1].letGo).toEqual(["palm_r", "ball_l"]); // in the order of the anchors
    expect(one.clip.keys[0]).not.toHaveProperty("letGo");
    const both = withLetGo(one, 1, ["ball_l", "ball_r", "back"], order);
    expect(both.clip.keys[1].letGo).toEqual(["ball", "back"]);
    expect(lettingGo(both.clip.keys[1], anchors)).toEqual(["ball_r", "ball_l", "back"]); // a name without a side: both
    expect(lettingGo({ time: 0, pose: "a" }, anchors)).toEqual([]);
    expect(withLetGo(both, 1, [], order).clip.keys[1]).toEqual({ time: 1, pose: "b" }); // none: no `letGo`
    const back = putBack(both, 1, "n", { angles: {} }, { time: 0, pose: "n" });
    expect(back.clip.keys[1].letGo).toEqual(["ball", "back"]);
  });

  it("says why a key cannot let go of an anchor: the errors of the format that the key decides, and a clip not played", () => {
    const floor = { kind: "plane" as const, prop: "floor", point: [0, 0, 0] as Vec3, normal: [0, 1, 0] as Vec3 };
    const held = { ball_r: floor, ball_l: floor, back: { kind: "body" as const, anchor: "ball_r" } };
    expect(letGoNo(held, false, "ball_r")).toBeNull();
    expect(letGoNo(held, true, "ball_r")).toBe("last");
    expect(letGoNo(undefined, false, "ball_r")).toBe("unknown");
    expect(letGoNo(undefined, true, "ball_r")).toBe("last"); // a key with none after it: that first
    expect(letGoNo(held, false, "heel_r")).toBe("notHeld");
    expect(letGoNo({}, false, "ball_r")).toBe("notHeld"); // a clip that holds nothing there
    expect(letGoNo({ ball_r: floor }, false, "ball_r")).toBeNull(); // all it holds: the figure flies (DESIGN §37)
  });

  it("writes a key's hold with pins and its legs that reach as a motion file does", () => {
    const floor = { kind: "plane" as const, prop: "floor", point: [0, 0, 0] as Vec3, normal: [0, 1, 0] as Vec3 };
    const pin = { kind: "point" as const, point: [0.1, 0, 0.2] as Vec3 };
    const hold = { heel_r: floor, heel_l: floor, ball_r: pin, ball_l: pin };
    expect(keyOf(1.5, "p", hold, ["thigh_r", "thigh_l"], [])).toEqual({
      time: 1.5,
      pose: "p",
      hold: { heel: { prop: "floor" }, ball: { pin: true } },
      reach: ["thigh"],
    });
    expect(keyOf(0, "p", null, [], [])).toEqual({ time: 0, pose: "p" });
  });

  it("puts the clip and the poses made for it on a setup, and loops it", () => {
    const m = withSetup(made([0, "a"], [1, "b"]), "wall");
    expect([m.clip.setup, m.poses.a.setup, m.poses.b.setup]).toEqual(["wall", "wall", "wall"]);
    const off = withSetup(m, null);
    expect([off.clip.setup, off.poses.a.setup]).toEqual([undefined, undefined]);
    expect(withLoop(m, true).clip.loop).toBe(true);
    expect("loop" in withLoop(withLoop(m, true), false).clip).toBe(false);
  });

  it("names a new clip or pose by a name not taken", () => {
    const taken = new Set(["my_clip", "my_clip_2", "c_1"]);
    expect(unused((n) => taken.has(n), "my_clip")).toBe("my_clip_3");
    expect(unused((n) => taken.has(n), "c", true)).toBe("c_2");
  });

  it("goes into a file with its poses, each in the place of one of its name", () => {
    const file: MotionFile = {
      poses: { a: { angles: {} }, z: {} },
      clips: { c: { keys: [] }, d: { keys: [] } },
      setups: {},
    };
    const m = made([0, "a"], [1, "b"]);
    const saved = withClip(file, m);
    expect(Object.keys(saved)).toEqual(["poses", "clips", "setups"]);
    expect(Object.keys(saved.poses!)).toEqual(["a", "z", "b"]);
    expect(saved.poses!.a).toBe(m.poses.a);
    expect(Object.keys(saved.clips!)).toEqual(["c", "d"]);
    expect(saved.clips!.c).toBe(m.clip);
    expect(withClip(null, { ...m, poses: {} })).toEqual({ clips: { c: m.clip } });
  });
});

describe.each(FIXTURES)("%s saved by the viewer, as the pipeline bakes it", (fixture) => {
  const baked: Baked | null = read(`../../../build/verify/${fixture}.json`);
  const rig = meta && new Rig(meta);
  const holds = meta && baked && new Holds(meta, rig!, (name) => baked.surfaces[name]);
  const saved = read(`../../../tests/data/${fixture}.motion.json`);
  const skip = !meta || !examples || !baked || !saved; // without the built files, or before the test that saves it ran

  it.skipIf(skip)("is the file the pipeline baked", () => {
    expect(baked!.motion).toEqual(saved);
    expect(rig!.joints.map((j) => j.name)).toEqual(baked!.jointNames);
  });

  it.skipIf(skip)("plays every clip of it as the pipeline bakes it", { timeout: 120000 }, () => {
    const file = open(rig!, holds!, meta!, examples!, saved, baked!.name);
    expect(file.clips.map((c) => c.name)).toEqual(baked!.clips.map((c) => c.name));
    for (const clip of file.clips) {
      const reference = baked!.clips.find((c) => c.name === clip.name)!;
      expect(clip.frames.rotations.length, clip.name).toBe(reference.frames);
      // what holds from which time, the anchors let go of among them
      const timeline = (entries: { time: number; hold: Record<string, unknown> }[]) =>
        entries.map(({ time, hold }) => [time, Object.keys(hold).sort()]);
      expect(timeline(clip.holds ?? []), clip.name).toEqual(timeline(reference.holds ?? []));
      let [off, away] = [0, 0];
      clip.frames.rotations.forEach((frame, f) => {
        frame.forEach((q, j) => {
          const given = reference.rotations[rig!.joints[j].name];
          const expected = given ? new THREE.Quaternion(...given[f]).normalize() : new THREE.Quaternion();
          off = Math.max(off, THREE.MathUtils.radToDeg(q.angleTo(expected)));
        });
        const [a, b] = [clip.frames.rootTranslation[f], reference.rootTranslation[f]];
        away = Math.max(away, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
      });
      expect(off, clip.name).toBeLessThan(DEGREES);
      expect(away, clip.name).toBeLessThan(METRES);
    }
  });
});
