import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { type Skin, Holds } from "./holds";
import { type KeyPose, playClip, sample, solvePose } from "./keys";
import type { HoldSpec, KeySpec, Meta, MotionFile, Quat, Vec3 } from "./meta";
import { Rig } from "./rig";

// The sampler and the placement of a clip's frames from the examples' keys (dist/human-muscle-rig.motion.json), held
// to the pipeline: its sampled frames before placement (build/verify/holds.json for the clips that hold, else
// baked.json) and its baked frames (build/verify/baked.json). Those tests skip without the built files.
const read = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
const meta: Meta | null = read("../../../unreleased/dist/human-muscle-rig.json");
const examples: MotionFile | null = meta?.files.motion ? read(`../../../unreleased/dist/${meta.files.motion}`) : null;
const baked: {
  clips: { name: string; frames: number; rotations: Record<string, Quat[]>; rootTranslation: Vec3[] }[];
} | null = read("../../../build/verify/baked.json");
const held: {
  clips: Record<string, { lift: number[]; rotations: Quat[][] }>;
  surfaces: Record<string, Skin>;
} | null = read("../../../build/verify/holds.json");
const floor: { surfaces: Record<string, Skin> } | null = read("../../../build/verify/motion.json");

const SAMPLED = 0.001; // degrees: the examples' angles are rounded to 4 decimals (0.00007°)
const DEGREES = 0.01; // as motion.test.ts
const METRES = 1e-4;
const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));
const metres = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const quat = (q: Quat) => new THREE.Quaternion(...q).normalize();

describe.skipIf(!meta || !examples || !baked || !held || !floor)("the sampler on the examples' clips", () => {
  if (!meta || !examples || !baked || !held || !floor) return;
  const rig = new Rig(meta);
  const holds = new Holds(meta!, rig, (name) => ({ ...floor!.surfaces, ...held!.surfaces })[name]);
  const clips = Object.keys(examples!.clips!);
  const bakedOf = (name: string) => baked!.clips.find((clip) => clip.name === name)!;

  it("has every clip baked", () => {
    expect(baked!.clips.map((clip) => clip.name).sort()).toEqual([...clips].sort());
    expect(Object.keys(held!.clips).every((name) => clips.includes(name))).toBe(true);
  });

  it.each(clips)("samples %s as the pipeline does, before placement", (name) => {
    const clip = examples!.clips![name];
    const poses = Object.fromEntries(clip.keys.map((key) => [key.pose, solvePose(rig, examples!, key.pose)]));
    const { times, rotations, lift } = sample(clip.keys, poses);
    expect(rotations.length, name).toBe(bakedOf(name).frames);
    const expected = (f: number, j: number): THREE.Quaternion => {
      if (held!.clips[name]) return quat(held!.clips[name].rotations[f][j]);
      const given = bakedOf(name).rotations[rig.joints[j].name];
      return given ? quat(given[f]) : new THREE.Quaternion();
    };
    let off = 0;
    rotations.forEach((frame, f) => {
      expect(times[f]).toBe(f / 30);
      frame.forEach((q, j) => (off = Math.max(off, degrees(q, expected(f, j)))));
      if (held!.clips[name]) lift.forEach((v, g) => expect(v, name).toBeCloseTo(held!.clips[name].lift[g], 6));
    });
    expect(off, name).toBeLessThan(SAMPLED);
  });

  it.each(clips)("places %s as the pipeline bakes it", { timeout: 120000 }, (name) => {
    const { rotations, rootTranslation } = playClip(rig, holds, meta!, examples!, name);
    const reference = bakedOf(name);
    expect(rotations.length, name).toBe(reference.frames);
    let [off, away] = [0, 0];
    rotations.forEach((frame, f) => {
      frame.forEach((q, j) => {
        const given = reference.rotations[rig.joints[j].name];
        off = Math.max(off, degrees(q, given ? quat(given[f]) : new THREE.Quaternion()));
      });
      away = Math.max(away, metres(rootTranslation[f], reference.rootTranslation[f]));
    });
    expect(off, name).toBeLessThan(DEGREES);
    expect(away, name).toBeLessThan(METRES);
  });

  it("refuses legs that reach without their feet held, as the pipeline does", () => {
    const stand = examples!.poses!.squat_stand;
    const play = (reach: string[], hold?: HoldSpec) =>
      playClip(
        rig,
        holds,
        meta!,
        {
          poses: { s: { angles: stand.angles, reach, hold } },
          clips: {
            c: {
              keys: [
                { time: 0, pose: "s" },
                { time: 1, pose: "s" },
              ],
            },
          },
        },
        "c",
      );
    const floor: HoldSpec = { heel: { prop: "floor" }, ball: { prop: "floor" } };
    expect(() => play(["thigh"])).toThrow(/clip c at 0 s: thigh_r reaches, so heel_r and ball_r need a hold/);
    expect(() => play(["upper_arm"], floor)).toThrow(
      /upper_arm_r reaches, so one anchor of its hand needs a hold, not \[\]/,
    );
    expect(() => play(["forearm"], floor)).toThrow(
      /reach takes legs and arms \(upper_arm\), and forearm_r has no heel and/,
    );
    expect(() => play(["foo"], floor)).toThrow(/reach names no joint 'foo'/);
    expect(() => play(["thigh"], floor)).not.toThrow();
  });
});

describe("the sampler on made-up keys", () => {
  // one joint turned about z by an angle; pose "a" at rest
  const turn = (degrees: number, lift = 0): KeyPose => ({
    rotations: [new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), THREE.MathUtils.degToRad(degrees))],
    lift,
  });
  const poses = { a: turn(0), b: turn(40, 0.2), c: turn(90), d: turn(-30) };
  const angle = (q: THREE.Quaternion) => THREE.MathUtils.radToDeg(q.angleTo(new THREE.Quaternion()));
  const keys = (...list: [number, string, Partial<KeySpec>?][]): KeySpec[] =>
    list.map(([time, pose, more]) => ({ time, pose, ...more }));

  it("runs frame i at i / 30 up to the duration, standing at the first and last key", () => {
    const { times, rotations } = sample(keys([0, "a"], [0.5, "c"]), poses);
    expect(times.length).toBe(16);
    expect(times[15]).toBe(0.5);
    expect(angle(rotations[0][0])).toBeCloseTo(0, 9);
    expect(angle(rotations[15][0])).toBeCloseTo(90, 9);
  });

  it("eases between keys that stop, the lift going the same way", () => {
    const { rotations, lift } = sample(keys([0, "a"], [1, "b"]), poses, 4);
    // u(0.25) = 0.15625 of the way, u(0.5) = half
    expect(angle(rotations[1][0])).toBeCloseTo(40 * 0.15625, 9);
    expect(angle(rotations[2][0])).toBeCloseTo(20, 9);
    expect(lift[2]).toBeCloseTo(0.1, 12);
  });

  it("takes the shorter way round", () => {
    const { rotations } = sample(keys([0, "a"], [1, "d"]), { ...poses, d: turn(350) }, 2);
    expect(angle(rotations[1][0])).toBeCloseTo(5, 9);
  });

  it("reaches a passed key where the shared clock shows its time, and not at the key's time", () => {
    const fps = 5000;
    const run = keys([0, "a"], [0.4, "b", { pass: true }], [1.2, "c"]);
    const { rotations } = sample(run, poses, fps);
    // the clock reaches 0.4 s when u(s) = 1/3, s = t / 1.2
    let [low, high] = [0, 1];
    for (let i = 0; i < 60; i++) {
      const s = (low + high) / 2;
      [low, high] = s * s * (3 - 2 * s) < 1 / 3 ? [s, high] : [low, s];
    }
    const near = (f: number) => degrees(rotations[f][0], poses.b.rotations[0]);
    const f = Math.round(((low + high) / 2) * 1.2 * fps);
    expect(near(f)).toBeLessThan(0.01);
    expect(near(Math.round(0.4 * fps))).toBeGreaterThan(1);
    // the same keys without the pass stop at b at 0.4 s
    const stopped = sample(keys([0, "a"], [0.4, "b"], [1.2, "c"]), poses, fps);
    expect(degrees(stopped.rotations[Math.round(0.4 * fps)][0], poses.b.rotations[0])).toBeLessThan(1e-9);
  });

  it("does not stop at a passed key", () => {
    // equal times: the middle key is reached at the middle, moving at the speed of the chord between its neighbours
    const { rotations } = sample(keys([0, "a"], [1, "b", { pass: true }], [2, "c"]), poses, 100);
    expect(degrees(rotations[100][0], poses.b.rotations[0])).toBeLessThan(1e-9);
    const step = angle(rotations[101][0]) - angle(rotations[100][0]);
    expect(step).toBeGreaterThan(0.5 * (90 / 2) * (1.5 / 100)); // an eased stop would crawl
  });

  it("throws a hop as a parabola in the time between its keys, on top of the lift", () => {
    const { lift } = sample(keys([0, "a"], [1, "a", { hop: 0.1 }]), poses, 4);
    expect(lift[2]).toBeCloseTo(0.1, 12);
    expect(lift[1]).toBeCloseTo(0.075, 12);
    expect(lift[4]).toBeCloseTo(0, 12);
    const up = sample(keys([0, "a"], [1, "b", { hop: 0.1 }]), poses, 4);
    expect(up.lift[2]).toBeCloseTo(0.1 + 0.1, 12); // half the way up (u = 1/2) plus the hop
  });

  it("stands still on a clip of one pose", () => {
    const { rotations, lift } = sample(keys([0, "b"], [0.7, "b"]), poses);
    for (const frame of rotations) expect(degrees(frame[0], poses.b.rotations[0])).toBeLessThan(1e-12);
    for (const v of lift) expect(v).toBeCloseTo(0.2, 12);
  });

  it("throws the pipeline's errors", () => {
    const fails = (run: KeySpec[], message: RegExp) => expect(() => sample(run, poses, 30, "clip x")).toThrow(message);
    fails(keys([0.1, "a"], [1, "b"]), /clip x: the keys begin at 0 s and follow each other in time/);
    fails(keys([0, "a"], [1, "b"], [1, "c"]), /follow each other in time/);
    fails(keys([0, "a"], [1, "b"], [0.5, "c"]), /follow each other in time/);
    fails(keys([0, "a"], [1, "b"], [2, "e"], [3, "f"]), /clip x: no pose 'e' at 2 s, 'f' at 3 s/);
    fails(keys([0, "a", { pass: true }], [1, "b"], [2, "c"]), /stops at its first and last key; they cannot pass/);
    fails(keys([0, "a"], [1, "b"], [2, "c", { pass: true }]), /they cannot pass/);
    fails(keys([0, "a"]), /begin at 0 s/);
  });
});
