import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { DEGREES, METRES, built, degrees, examples, meta, metres, quat, restedSurfaces } from "./built";
import { Holds } from "./holds";
import { type KeyPose, holdOf, playClip, sample, solvePose, tiesBands } from "./keys";
import { Together } from "./limits";
import type { HoldSpec, KeySpec, Meta, PropSpec, Quat, Vec3 } from "./meta";
import { Rig } from "./rig";

const baked: {
  clips: { name: string; frames: number; rotations: Record<string, Quat[]>; rootTranslation: Vec3[] }[];
} | null = built("build/verify/baked.json");
const held: { clips: Record<string, { lift: number[]; rotations: Quat[][] }> } | null =
  built("build/verify/holds.json");
const surfaces = restedSurfaces();

const SAMPLED = 0.001;
const CROUCHED = [
  [129, 24.6, 7, 148, 22, 17.6, 10.5],
  [120, 25, 10, 135, 25, 15, 10],
  [104, 34.6, 31, 154.4, 8.6, 3, -5.2],
];
const TWISTED = [120, 15, 0, 140, 40, 40, -15];

describe.skipIf(!examples || !baked || !surfaces)("the sampler on the examples' clips", () => {
  if (!meta || !examples || !baked || !surfaces) return;
  const rig = new Rig(meta);
  const holds = new Holds(meta!, rig, (name) => surfaces[name]);
  const clips = Object.keys(examples!.clips!);
  const bakedOf = (name: string) => baked!.clips.find((clip) => clip.name === name)!;

  it("has every clip baked", () => {
    expect(baked!.clips.map((clip) => clip.name).sort()).toEqual([...clips].sort());
    expect(Object.keys(held!.clips).every((name) => clips.includes(name))).toBe(true);
  });

  it.each(clips)("samples %s as the pipeline does, before placement", (name) => {
    const clip = examples!.clips![name];
    const poses = Object.fromEntries(clip.keys.map((key) => [key.pose, solvePose(rig, examples!, key.pose)]));
    const { times, rotations, lift } = sample(clip.keys, poses, 30, name, rig.hinges);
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
    expect(off, name).toBeLessThan(2 * DEGREES);
    expect(away, name).toBeLessThan(2 * METRES);
  });

  it("bends legs right up over the floor without turning a shin into the thigh bone", () => {
    const hold: HoldSpec = { heel: { prop: "floor" }, ball: { prop: "floor" } };
    const keys = [0, 1].map((time) => ({ time, pose: "crouched" }));
    const together = new Together(rig, meta!);
    const placed = ([flexion, abduction, rotation, bend, turn, dorsiflexion, inversion]: number[]) => {
      const leg = {
        upper_arm: { flexion: 90 },
        thigh: { flexion, abduction, rotation },
        shin: { flexion: bend, rotation: turn },
        foot: { dorsiflexion, inversion },
      };
      const angles = Object.fromEntries(Object.entries(leg).flatMap(([j, a]) => ["_r", "_l"].map((s) => [j + s, a])));
      const motion = { poses: { crouched: { angles, hold, reach: ["thigh"] } }, clips: { c: { keys } } };
      return rig.anglesOf(playClip(rig, holds, meta!, motion, "c").rotations[0]);
    };
    for (const given of CROUCHED) {
      const found = placed(given);
      expect(found.shin_r.flexion).toBeGreaterThan(130);
      const past = together.outside(found).filter(({ rule, by }) => rule === "knee_rotation" && by > 1e-3);
      expect(past, `${given}`).toEqual([]);
    }
    expect(() => placed(TWISTED)).toThrow(/thigh_r cannot reach/);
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

describe("what a hold may ask for, as pipeline/anchors.py and pipeline/props.py have it", () => {
  const point = (joint: string) => ({ joint, offset: [0, 0, 0], region: [] });
  const anchors = {
    ...{ palm_r: { ...point("hand_r"), along: [1, 0, 0] }, palm_l: { ...point("hand_l"), along: [1, 0, 0] } },
    ...{ knee_r: point("shin_r"), knee_l: point("shin_l"), back: { region: ["spine_03"] } },
  } as unknown as Meta["anchors"];
  const props: PropSpec[] = [
    { id: "bar", kind: "cylinder", at: [0, 2, 0], axis: "x", radius: 0.014, length: 1.2 },
    { id: "step", kind: "box", at: [0, 0.1, 0], size: [0.4, 0.2, 0.3] },
    { id: "ring", kind: "ring", at: [0, 3, 0], strap: 0.5, radius: 0.1, tube: 0.014 },
  ];
  const hold = (spec: HoldSpec) => holdOf(spec, props, anchors);

  it.each<[HoldSpec, RegExp]>([
    [{ palm_r: { prop: "floor", at: 0.1 } }, /the floor takes a hold as it is/],
    [{ palm_r: { prop: "floor", face: "top" } }, /the floor takes a hold as it is/],
    [{ palm_r: { prop: "bar", face: "top" } }, /bar is a cylinder and has no face 'top'/],
    [{ palm_r: { prop: "step", at: 0.1 } }, /step is a box: `at` only places a hold along a cylinder/],
    [{ palm_r: { prop: "ring", at: 0.1 } }, /ring is a ring/],
    [{ palm: { prop: "floor" }, palm_r: { prop: "bar" } }, /palm_r is held twice/],
    [{ elbow: { prop: "floor" } }, /no anchor elbow/],
    [{ back: { prop: "bar" } }, /back is a region: it can only rest on a plane/],
    [{ back: { pin: true } }, /back is a region/],
    [{ palm_r: { anchor: "palm_r" } }, /palm_r: a hold on the body holds a point on the point of another anchor/],
    [{ palm_r: { anchor: "back" } }, /on the point of another anchor/],
  ])("refuses %j", (spec, message) => {
    expect(() => hold(spec)).toThrow(message);
  });

  it("takes what stands beside each other", () => {
    expect(Object.keys(hold({ palm: { anchor: "knee" }, back: { prop: "step", face: "front" } }))).toEqual([
      "palm_r",
      "palm_l",
      "back",
    ]);
    const band = { id: "band", kind: "band", at: [0, 0, 0], length: 0.5, longest: 1, radius: 0.005 };
    const tied = (anchor: string) => tiesBands("s", [{ ...band, anchor } as PropSpec], anchors);
    expect(() => tied("palm_r")).not.toThrow();
    for (const anchor of ["palm", "back"])
      expect(() => tied(anchor)).toThrow(`setup s: band band ends at a point anchor with its side, not '${anchor}'`);
  });
});

describe("the sampler on made-up keys", () => {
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
    expect(angle(rotations[1][0])).toBeCloseTo(40 * 0.15625, 9);
    expect(angle(rotations[2][0])).toBeCloseTo(20, 9);
    expect(lift[2]).toBeCloseTo(0.1, 12);
  });

  it("takes the shorter way round", () => {
    const { rotations } = sample(keys([0, "a"], [1, "d"]), { ...poses, d: turn(350) }, 2);
    expect(angle(rotations[1][0])).toBeCloseTo(5, 9);
  });

  it("takes the way through the rest pose where a joint has one axis, also when it is the longer one", () => {
    const [ends, hinge] = [{ down: turn(-178), up: turn(6) }, [new THREE.Vector3(0, 0, 1)]];
    for (const [from, to] of [
      ["down", "up"],
      ["up", "down"],
    ]) {
      const { rotations } = sample(keys([0, from], [1, to]), ends, 2, "clip", hinge);
      expect(degrees(rotations[1][0], turn(-86).rotations[0])).toBeLessThan(1e-4);
      for (const time of [0.3, 0.6]) {
        const run = keys([0, from], [time, to, { pass: true }], [1.2, from]);
        const passed = sample(run, ends, 30, "clip", hinge).rotations;
        passed.slice(1).forEach(([q], f) => expect(degrees(q, passed[f][0])).toBeLessThan(30));
      }
    }
  });

  it("reaches a passed key where the shared clock shows its time, and not at the key's time", () => {
    const fps = 5000;
    const run = keys([0, "a"], [0.4, "b", { pass: true }], [1.2, "c"]);
    const { rotations } = sample(run, poses, fps);
    let [low, high] = [0, 1];
    for (let i = 0; i < 60; i++) {
      const s = (low + high) / 2;
      [low, high] = s * s * (3 - 2 * s) < 1 / 3 ? [s, high] : [low, s];
    }
    const near = (f: number) => degrees(rotations[f][0], poses.b.rotations[0]);
    const f = Math.round(((low + high) / 2) * 1.2 * fps);
    expect(near(f)).toBeLessThan(0.01);
    expect(near(Math.round(0.4 * fps))).toBeGreaterThan(1);
    const stopped = sample(keys([0, "a"], [0.4, "b"], [1.2, "c"]), poses, fps);
    expect(degrees(stopped.rotations[Math.round(0.4 * fps)][0], poses.b.rotations[0])).toBeLessThan(1e-9);
  });

  it("does not stop at a passed key", () => {
    const { rotations } = sample(keys([0, "a"], [1, "b", { pass: true }], [2, "c"]), poses, 100);
    expect(degrees(rotations[100][0], poses.b.rotations[0])).toBeLessThan(1e-9);
    const step = angle(rotations[101][0]) - angle(rotations[100][0]);
    expect(step).toBeGreaterThan(0.5 * (90 / 2) * (1.5 / 100));
  });

  it("throws a hop as a parabola in the time between its keys, on top of the lift", () => {
    const { lift } = sample(keys([0, "a"], [1, "a", { hop: 0.1 }]), poses, 4);
    expect(lift[2]).toBeCloseTo(0.1, 12);
    expect(lift[1]).toBeCloseTo(0.075, 12);
    expect(lift[4]).toBeCloseTo(0, 12);
    const up = sample(keys([0, "a"], [1, "b", { hop: 0.1 }]), poses, 4);
    expect(up.lift[2]).toBeCloseTo(0.1 + 0.1, 12);
  });

  it("stands still on a clip of one pose", () => {
    const { rotations, lift } = sample(keys([0, "b"], [0.7, "b"]), poses);
    for (const frame of rotations) expect(degrees(frame[0], poses.b.rotations[0])).toBeLessThan(1e-12);
    for (const v of lift) expect(v).toBeCloseTo(0.2, 12);
  });

  it("checks the keys at once and works the frames out once, as they are first read", () => {
    let read = 0;
    const counted = ({ rotations, lift }: KeyPose): KeyPose => ({
      get rotations() {
        read++;
        return rotations;
      },
      lift,
    });
    const frames = sample(keys([0, "a"], [1, "c"]), { a: counted(poses.a), c: counted(poses.c) });
    expect([frames.times.length, read]).toEqual([31, 0]);
    expect(frames.rotations).toBe(frames.rotations);
    expect([frames.rotations.length, frames.lift.length, read]).toEqual([31, 31, 2]);
  });

  it("counts no frame before it is asked for, so that a file may have thousands of long clips", () => {
    const before = process.memoryUsage().heapUsed;
    const clips = Array.from({ length: 3000 }, () => sample(keys([0, "a"], [300, "c"]), poses));
    expect(process.memoryUsage().heapUsed - before).toBeLessThan(50e6);
    expect(clips[0].times.length).toBe(9001);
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
