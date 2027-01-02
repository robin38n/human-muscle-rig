import { describe, expect, it } from "vitest";
import { poseSpec } from "../debug";
import {
  DEGREES,
  METRES,
  built,
  degrees,
  examples,
  meta,
  metres,
  quat,
  restedSurfaces,
  rounded,
  shipped,
} from "./built";
import { type SavedHold, Holds, placesOf } from "./holds";
import { holdOf, playClip, reachOf } from "./keys";
import { unused } from "./making";
import type { Hold, HoldSpec, Meta, MotionFile, PortsFile, PropSpec, Vec3 } from "./meta";
import { type Own, based, checked, formatFile, holdSpec, open, spelled, withPose } from "./motionfile";
import { type Angles, Rig, fromRotations } from "./rig";

const surfaces = restedSurfaces();
const ports: PortsFile | null = shipped(meta?.files.ports);

const base: { file: MotionFile; angles: Record<string, Angles> } | null = examples &&
  built("build/verify/written.json") && {
    file: built("tests/data/base-rule.motion.json"),
    angles: built("tests/data/base-rule.angles.json"),
  };

function readFlow(text: string): unknown {
  let i = 0;
  const blank = () => {
    while (text[i] === " ") i++;
  };
  const word = () => {
    const from = i;
    while (i < text.length && !" ,:]}".includes(text[i])) i++;
    const w = text.slice(from, i);
    return /^-?[\d.]+$/.test(w) ? Number(w) : w;
  };
  const value = (): unknown => {
    blank();
    const open = text[i];
    if (open !== "{" && open !== "[") return word();
    i++;
    const [list, mapping]: [unknown[], Record<string, unknown>] = [[], {}];
    for (;;) {
      blank();
      if (text[i] === "}" || text[i] === "]") {
        i++;
        return open === "[" ? list : mapping;
      }
      if (open === "[") list.push(value());
      else {
        const key = String(word());
        blank();
        i++;
        mapping[key] = value();
      }
      blank();
      if (text[i] === ",") i++;
    }
  };
  return value();
}

const MINE: MotionFile = {
  poses: {
    low: {
      base: "squat_bottom",
      angles: { shin: { flexion: 102, rotation: -23.9 }, spine: { flexion: 4 } },
      chains: { neck: { rotation: [0, 2, 4] } },
    },
    reached: { base: "squat_stand", angles: { root: { flexion: 8 } }, reach: ["thigh"] },
    on_box: {
      setup: "box_step",
      angles: { thigh_r: { flexion: 60 }, shin_r: { flexion: 70 } },
      hold: { heel_r: { prop: "step" }, ball_l: { prop: "floor" }, heel_l: { prop: "floor" } },
    },
    hop_up: { angles: { upper_arm: { flexion: 60 } }, lift: 0.1, hang: ["upper_arm"] },
    stand_again: { base: "stand" },
  },
  clips: {
    sink: {
      loop: true,
      checkAt: [0.5],
      keys: [
        { time: 0, pose: "squat_stand" },
        { time: 0.5, pose: "squat_50", pass: true },
        { time: 1, pose: "low", hold: { heel: { pin: true }, ball: { pin: true } } },
        { time: 1.6, pose: "squat_stand" },
      ],
    },
  },
  setups: { box_step: { props: [{ id: "step", kind: "box", at: [0.1, 0.1, 0.3], size: [0.4, 0.2, 0.3] }] } },
};

describe("reading a motion file", () => {
  it("takes the words that say how a prop looks, one it does not know as well", () => {
    const bar: PropSpec = { id: "bar", kind: "cylinder", at: [0, 1, 0], axis: "x", radius: 0.014, length: 1.2 };
    const props = [
      { ...bar, finish: "steel", bend: 0.12 },
      { id: "gate", kind: "box", at: [0, 1, 2], size: [1, 2, 0.1], finish: "gold", edge: 0.05 },
    ] as PropSpec[];
    expect(checked({ setups: { s: { props } } }).setups!.s.props).toEqual(props);
  });

  it.each([
    ['{"poses": {"a": {"angles": {"j1": {"flexion": "far"}}}}}', "poses/a/angles/j1/flexion"],
    ['{"poses": {"a": {"chains": {"all": {"flexion": 3}}}}}', "poses/a/chains/all/flexion"],
    ['{"poses": {"a": {"hold": {"palm": {"prop": "bar", "face": "inside"}}}}}', "poses/a/hold/palm"],
    ['{"poses": {"a": {"hold": {"palm": {"prop": "pin"}}}}}', "poses/a/hold/palm"],
    ['{"poses": {"a": {"lift": -0.1}}}', "poses/a/lift"],
    ['{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}]}}}', "clips/c/keys"],
    ['{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}, {"time": 1, "pose": "a", "pause": 1}]}}}', "keys/1"],
    ['{"moves": {}}', "moves"],
    ['{"poses": {"a": {"j1": {"flexion": 10}}}}', "poses/a: unknown entry 'j1'"],
    ['{"poses": {"a": {"public": true}}}', "poses/a: unknown entry 'public'"],
    ['{"poses": {"a": {"hold": {"palm": "bar"}}}}', "poses/a/hold/palm"],
    ['{"clips": {"c": {"keys": [[0, "a"], [1, "a"]]}}}', "clips/c/keys/0"],
    [
      '{"clips": {"c": {"check_at": [1], "keys": [{"time": 0, "pose": "a"}, {"time": 1, "pose": "a"}]}}}',
      "clips/c: unknown entry 'check_at'",
    ],
    ['{"poses": {"Big": {}}}', "'Big' is no name"],
    ['{"setups": {"s": {"props": [{"id": "floor", "kind": "box", "at": [0, 0, 0], "size": [1, 1, 1]}]}}}', "id"],
    ['{"setups": {"s": {"props": [{"id": "c", "kind": "cylinder", "at": [0, 0, 0], "axis": "w"}]}}}', "props/0"],
    [
      '{"setups": {"s": {"props": [{"id": "b", "kind": "box", "at": [0, 0, 0], "size": [1, 1, 1], "edge": 0}]}}}',
      "edge",
    ],
    [
      '{"setups": {"s": {"props": [{"id": "b", "kind": "box", "at": [0, 0, 0], "size": [1, 1, 1], "edge": 0.6}]}}}',
      "edge",
    ],
    [
      '{"setups": {"s": {"props": [{"id": "b", "kind": "box", "at": [0, 0, 0], "size": [1, 1, 1], "bend": 0.1}]}}}',
      "bend",
    ],
    [
      '{"setups": {"s": {"props": [{"id": "c", "kind": "cylinder", "at": [0, 0.2, 0], "axis": "x", "radius": 0.02, "length": 1, "bend": 0.3}]}}}',
      "props/0/bend",
    ],
    ["[1, 2]", "file: must be an object"],
    ['{"anchors": {"a": {"within": 0.1}}}', "anchors/a: needs a joint or a region"],
    ['{"anchors": {"a": {"region": ["hand"], "facing": [0, 0, 1]}}}', "anchors/a: `at` and `facing` need a joint"],
    ['{"poses": {"a": {"hold": {"palm": {"anchor": "knee", "prop": "floor"}}}}}', "poses/a/hold/palm"],
    ['{"poses": {"a": {"use": {"stretched": {"soleus": 1}}}}}', "poses/a/use: unknown entry 'stretched'"],
    ['{"poses": {"a": {"use": {"holds": {"soleus": 40}}}}}', "poses/a/use/holds/soleus: must lie between 0 and 1"],
    [
      '{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}, {"time": 1, "pose": "a"}], "effort": {"x": [5]}}}}',
      "c/effort/x",
    ],
    [
      '{"clips": {"c": {"keys": [{"time": 0, "pose": "a"}, {"time": 1e7, "pose": "a"}]}}}',
      "keys/1/time: must be at most",
    ],
    [
      '{"setups": {"s": {"props": [{"id": "b", "kind": "box", "at": [0, 0, 0], "size": [1e4, 1e4, 1], "finish": "concrete"}]}}}',
      "props/0/size/0: must be at most",
    ],
    [
      '{"setups": {"s": {"props": [{"id": "c", "kind": "cylinder", "at": [0, 0, 0], "axis": "x", "radius": 1, "length": 1e9}]}}}',
      "props/0/length: must be at most",
    ],
    ['{"poses": {"constructor": {}}}', "'constructor' is no name"],
    ['{"poses": {"a": {"constructor": {}}}}', "poses/a: unknown entry 'constructor'"],
    ['{"poses": {"a": {"__proto__": {}}}}', "poses/a: unknown entry '__proto__'"],
    [
      '{"poses": {"a": {"setup": "constructor", "hold": {"palm_r": {"prop": "floor"}}}}}',
      "poses/a/setup: must be a name",
    ],
    ['{"poses": {"a": {"base": "constructor"}}}', "poses/a/base: must be a name"],
    [
      '{"setups": {"s": {"props": [{"id": "b", "kind": "box", "at": [0, 0, 0], "size": [1, 1, 1]}, {"id": "b", "kind": "box", "at": [2, 0, 0], "size": [1, 1, 1]}]}}}',
      "setups/s: two props are called 'b'",
    ],
    [
      '{"setups": {"s": {"props": [{"id": "c", "kind": "cylinder", "at": [0, 1, 0], "axis": "y", "radius": 0.1, "length": 1, "finish": "tape"}]}}}',
      "props/0/finish: tape is a level cylinder",
    ],
  ])("refuses %s", (text, where) => {
    expect(() => checked(JSON.parse(text))).toThrow(new RegExp(where.replace(/[[\]{}]/g, "\\$&")));
  });

  it("takes what the schema allows", () => {
    expect(checked(MINE)).toBe(MINE);
    expect(checked({ $schema: "x", poses: { rest: {}, let_go: { use: {} } } })).toBeDefined();
    const use = { drives: { soleus: 0.8 }, holds: { gluteus_maximus: 0.2 } };
    const keys = MINE.clips!.sink.keys;
    const effort = { soleus_r: [10, 80], soleus_l: [20, 80] };
    expect(checked({ clips: { rise: { keys, use, effort } } })).toBeDefined();
    const ofOneSide = { use: { drives: { soleus_r: 0.8 } }, effort: { soleus: [10, 80] } };
    expect(checked({ clips: { rise: { keys, ...ofOneSide } } })).toBeDefined();
    if (examples) expect(checked(examples)).toBe(examples);
  });

  it("ties a band to a bent bar where its curves and legs are, as the pipeline measures it", () => {
    const bar = { id: "bar", kind: "cylinder", axis: "x", at: [0, 1, 0], radius: 0.02, length: 1, bend: 0.3 };
    const leg = { id: "leg", kind: "cylinder", axis: "y", at: [0.5, 0.5, 0], radius: 0.02, length: 1, bend: 0.3 };
    const tied = (at: number[], ...to: object[]) =>
      checked({
        setups: {
          s: {
            props: [...to, { id: "band", kind: "band", at, anchor: "palm_r", length: 0.5, longest: 1, radius: 0.005 }],
          },
        },
      });
    const half = 0.3 * Math.SQRT1_2;
    for (const at of [
      [0.1, 1, 0.02],
      [0.2 + half, 0.7 + half, 0.02],
      [-0.5, 0.71, 0.02],
    ])
      expect(tied(at, bar), `${at}`).toBeDefined();
    expect(tied([0.5, 0.6, 0.02], leg)).toBeDefined();
    expect(() => tied([0.5, 1, 0], bar)).toThrow(/band band is tied to a box, a cylinder or the floor/);
    expect(() => tied([0.5, 0.9, 0.02], leg)).toThrow(/band band is tied/);
  });

  it("fills in a base as the pipeline does: a name the pose gives replaces it, in angles and chains", () => {
    const poses = {
      a: {
        angles: { arm: { flexion: 10, abduction: 5 }, leg: { flexion: 3 } },
        chains: { spine: { flexion: [1, 2] } },
        lift: 0.1,
      },
      b: { base: "a", angles: { spine: { rotation: 4 } }, chains: { arm: { flexion: [7, 8] } } },
      c: { base: "b", hold: {} },
    };
    expect(based({}, poses, "b")).toEqual({
      angles: { leg: { flexion: 3 }, spine: { rotation: 4 } },
      chains: { arm: { flexion: [7, 8] } },
      lift: 0.1,
    });
    expect(based({}, poses, "c").hold).toEqual({});
    const marked = { a: { lift: 0.1, step: true, use: { drives: { soleus: 1 } } }, b: { base: "a" } };
    expect(based({}, marked, "b")).toEqual({ lift: 0.1 });
    expect(() => based({}, { a: { base: "x" } }, "a")).toThrow(/pose a: base 'x' does not exist/);
    expect(() => based({}, { a: { base: "b" }, b: { base: "a" } }, "a")).toThrow(/leads back to itself/);
  });
});

describe.skipIf(!examples || !surfaces)("motion files on the built model", { timeout: 120000 }, () => {
  if (!meta || !examples || !surfaces) return;
  const rig = new Rig(meta);
  const holds = new Holds(meta!, rig, (name) => surfaces[name]);
  const opened = (file: unknown, name = "mine.json") => open(rig, holds, meta!, examples!, file, name);

  it("adds a file's own places beside the metadata's, mirrored for twins, and holds one on another place", () => {
    const file: MotionFile = {
      anchors: {
        hip_point: { joint: "pelvis", at: [-0.09, 0.05, 0.12], facing: [0, 0, 2], region: ["pelvis"], within: 0.03 },
        knuckles: { joint: "hand", at: [-0.03, -0.09, 0.01], region: ["index_01", "hand"] },
      },
      poses: {
        hands_on_hips: {
          base: "stand",
          hold: { heel: { prop: "floor" }, ball: { prop: "floor" }, flat_palm: { anchor: "hip_point" } },
          hang: [],
        },
      },
    };
    const places = placesOf(rig, meta!, file.anchors);
    expect(places.hip_point_l).toEqual({
      joint: "pelvis",
      offset: [0.09, 0.05, 0.12],
      region: ["pelvis"],
      within: 0.03,
      facing: [0, 0, 1],
    });
    expect(places.knuckles_l.region).toEqual(["hand_l", "index_01_l"]);
    const mine = opened(file);
    expect(mine.poses.hands_on_hips.hold!.flat_palm_r).toEqual({ kind: "body", anchor: "hip_point_r" });
    expect(holds.anchors.get("hip_point_r")!.facing!.toArray()).toEqual([0, 0, 1]);
    const stand = opened({
      poses: { on_feet: { base: "stand", hold: { heel: { prop: "floor" }, ball: { prop: "floor" } } } },
    });
    expect(metres(mine.poses.hands_on_hips.rootTranslation, stand.poses.on_feet.rootTranslation)).toBeLessThan(1e-9);
    expect(() => placesOf(rig, meta!, { heel: { joint: "foot" } })).toThrow(/anchor heel is the rig's/);
  });

  it("spells out twins and chains, and adds a joint given twice", () => {
    const angles = spelled(rig, meta!, {
      angles: { upper_arm: { flexion: 10 }, upper_arm_r: { flexion: 5 }, spine: { flexion: 2 } },
      chains: { neck: { rotation: [1, 2, 3] } },
    });
    expect(angles.upper_arm_r).toEqual({ flexion: 15 });
    expect(angles.upper_arm_l).toEqual({ flexion: 10 });
    expect(Object.keys(angles).filter((j) => j.startsWith("spine_"))).toHaveLength(5);
    expect([angles.neck_01, angles.neck_02, angles.head]).toEqual([{ rotation: 1 }, { rotation: 2 }, { rotation: 3 }]);
    const fails = (spec: object, message: RegExp) => expect(() => spelled(rig, meta!, spec, "pose x")).toThrow(message);
    fails({ angles: { tail: { flexion: 1 } } }, /pose x: no joint or chain called 'tail'/);
    fails({ angles: { shin_r: { twist: 1 } } }, /pose x: shin_r has no rotation 'twist'/);
    fails({ chains: { neck: { rotation: [1, 2] } } }, /pose x: neck.rotation needs 3 angles/);
    fails({ angles: { neck: { rotation: 1 } }, chains: { neck: { rotation: [1, 2, 3] } } }, /given in both/);
  });

  it.skipIf(!ports)("spells out base, twins and chains as the pipeline does in the reference data for ports", () => {
    const { motion, poses } = ports!;
    for (const [name, pose] of Object.entries(poses)) {
      expect(spelled(rig, meta!, based({}, motion.poses!, name)), name).toEqual(pose.angles);
    }
  });

  it.skipIf(!base)(
    "builds a base on the examples as written: the angles the pipeline gives (tests/data/base-rule)",
    () => {
      for (const [name, expected] of Object.entries(base!.angles)) {
        const spec = based(examples!.poses!, base!.file.poses!, name);
        const got = spelled(rig, meta!, spec, name);
        const hung = new Set((spec.hang ?? []).flatMap((t) => [`${t}_r`, `${t}_l`]));
        for (const joint of new Set([...Object.keys(expected), ...Object.keys(got)])) {
          if (hung.has(joint)) continue;
          expect(Object.keys(got[joint] ?? {}).sort(), `${name}: ${joint}`).toEqual(
            Object.keys(expected[joint] ?? {}).sort(),
          );
          for (const [rotation, angle] of Object.entries(expected[joint] ?? {})) {
            expect(got[joint][rotation], `${name}: ${joint}.${rotation}`).toBeCloseTo(angle, 3);
          }
        }
      }
    },
  );

  it("builds on a file's own copy of an example as the file writes it: an entry replaces the joint's", () => {
    const own = {
      squat_bottom: structuredClone(examples!.poses!.squat_bottom),
      mine: { base: "squat_bottom", angles: { upper_arm_r: { flexion: 168 } } },
    };
    expect(spelled(rig, meta!, based(examples!.poses!, own, "mine")).upper_arm_r).toEqual({ flexion: 168 });
  });

  it("opens the examples as a file: every pose as the metadata places it, every clip as it ships", () => {
    const file = opened(examples, "human-muscle-rig.motion.json");
    for (const [name, pose] of Object.entries(meta!.poses)) {
      const mine = file.poses[name];
      const worst = Math.max(
        ...rig.joints.map((j) => degrees(quat(mine.rotations[j.name]), quat(pose.rotations[j.name] ?? [0, 0, 0, 1]))),
      );
      expect(worst, name).toBeLessThan(DEGREES);
      expect(metres(mine.rootTranslation, pose.rootTranslation), name).toBeLessThan(METRES);
      expect(rounded(mine.hold ?? {}), name).toEqual(rounded(pose.hold ?? {}));
      expect(mine.setup, name).toBe(pose.setup);
    }
    expect(file.clips.map((c) => c.name)).toEqual(meta!.clips.map((c) => c.name));
    for (const clip of file.clips) {
      const shipped = meta!.clips.find((c) => c.name === clip.name)!;
      expect([clip.duration, clip.loop, clip.setup], clip.name).toEqual([
        shipped.duration,
        shipped.loop,
        shipped.setup,
      ]);
      expect(clip.holds ?? [], clip.name).toEqual(shipped.holds ?? []);
    }
    expect(file.reach.squat_bottom).toEqual(["thigh_r", "thigh_l"]);
    expect(file.hung).toEqual({});
  });

  it("opens a file of its own on top of the examples, as pipeline motion reads it", () => {
    const file = opened(MINE);
    expect(Object.keys(file.poses)).toEqual(Object.keys(MINE.poses!));
    const low = fromRotations(rig, file.poses.low.rotations);
    const shin = rig.decompose(rig.index.get("shin_r")!, low[rig.index.get("shin_r")!]);
    expect(Math.abs(shin.flexion - 102)).toBeGreaterThan(0.1);
    expect(Math.abs(shin.flexion - 102)).toBeLessThan(5);
    expect(file.poses.low.hold).toEqual(meta!.poses.squat_bottom.hold);
    expect(file.reach.low).toEqual(["thigh_r", "thigh_l"]);
    const step = file.poses.on_box;
    expect(step.setup).toBe("box_step");
    expect(step.hold!.heel_r).toEqual({ kind: "plane", prop: "step", point: [0.1, 0.2, 0.3], normal: [0, 1, 0] });
    expect(file.setups).toEqual({ box_step: MINE.setups!.box_step.props });
    expect(file.hung).toEqual({ hop_up: ["upper_arm"], stand_again: ["upper_arm"] });
    expect(file.poses.hop_up.rootTranslation[1]).toBeGreaterThan(file.poses.stand_again.rootTranslation[1] + 0.05);
    const [sink] = file.clips;
    expect([sink.name, sink.duration, sink.loop, sink.frames.times.length]).toEqual(["sink", 1.6, true, 49]);
    expect(sink.holds!.map((h) => h.time)).toEqual([0, 1]);
    expect(sink.frames.reach).toEqual([{ time: 0, reach: ["thigh_r", "thigh_l"] }]);
  });

  it("opens and plays a file whose arm reaches the floor by a place of its own on the hand", () => {
    const { offset } = meta!.anchors.flat_palm_r;
    const file = opened({
      anchors: { own_spot: { joint: "hand", at: offset, region: ["hand"] } },
      poses: { on_spot: { base: "pike", hold: { own_spot: { prop: "floor" }, ball: { prop: "floor" } } } },
      clips: {
        held: {
          keys: [
            { time: 0, pose: "on_spot" },
            { time: 1, pose: "on_spot" },
          ],
        },
      },
    });
    expect(file.reach.on_spot).toEqual(["upper_arm_r", "upper_arm_l"]);
    const [{ frames }] = file.clips;
    expect(frames.times.length).toBe(31);
    for (const name of ["own_spot_r", "own_spot_l"]) {
      const spot = holds.anchors.get(name)!;
      frames.rotations.forEach((q, f) => {
        const at = holds.at(spot, rig.world(q, frames.rootTranslation[f]));
        expect(Math.abs(at.y), `${name} frame ${f}`).toBeLessThan(0.005);
      });
    }
  });

  it("takes the same hold at two keys for one, in whatever order they name its anchors", () => {
    const ring = { kind: "ring", strap: 0.5, radius: 0.104, tube: 0.014 };
    const props = [
      { ...ring, id: "ring_r", at: [-0.25, 3, 0] },
      { ...ring, id: "ring_l", at: [0.25, 3, 0] },
    ];
    const hold = { palm_r: { prop: "ring_r" }, palm_l: { prop: "ring_l" } };
    const reversed = Object.fromEntries(Object.entries(hold).reverse());
    const keys = [0, 1].map((time) => ({ time, pose: time ? "then" : "first" }));
    const { clips } = opened({
      poses: { first: { setup: "rings", hold }, then: { setup: "rings", hold: reversed } },
      clips: { c: { setup: "rings", keys } },
      setups: { rings: { props } },
    });
    expect(clips[0].holds).toHaveLength(1);
  });

  it("names what it cannot show, and the place", () => {
    const fails = (file: object, message: RegExp) => expect(() => opened(file)).toThrow(message);
    fails({ poses: { a: { base: "nowhere" } } }, /pose a: base 'nowhere' does not exist/);
    const letting = (letGo: string[]) => ({
      poses: { a: { base: "squat_stand" } },
      clips: {
        c: {
          keys: [
            { time: 0, pose: "a", letGo },
            { time: 1, pose: "a" },
          ],
        },
      },
    });
    fails(letting(["flat_palm"]), /clip c at 0 s: lets go of flat_palm_r, which it does not hold/);
    fails(letting([]), /clips\/c\/keys\/0\/letGo: needs at least 1/);
    expect(() => opened(letting(["heel", "ball"]))).not.toThrow();
    const flying = (landing: object) => ({
      ...letting([]),
      clips: {
        c: {
          keys: [
            { time: 0, pose: "a", letGo: ["heel", "ball"] },
            { time: 1, pose: "stand", ...landing },
          ],
        },
      },
    });
    fails(flying({}), /clip c: flies to its end; a later key has to take a hold/);
    fails(flying({ hold: { heel: { pin: true } } }), /clip c at 1 s: comes down on pins alone/);
    const late = {
      ...letting([]),
      clips: {
        c: {
          keys: [
            { time: 0, pose: "a" },
            { time: 1, pose: "a", letGo: ["heel_r"] },
          ],
        },
      },
    };
    fails(late, /clip c at 1 s: lets go at the last key; a later key has to follow/);
    fails({ poses: { a: { setup: "gym" } } }, /pose a: no setup 'gym'/);
    fails({ poses: { a: { angles: { knee: { flexion: 1 } } } } }, /pose a: no joint or chain called 'knee'/);
    fails(
      { poses: { a: { hold: { heel: { prop: "floor" } }, lift: 0.1 } } },
      /pose a: `lift` belongs to the floor rule/,
    );
    fails({ poses: { a: { reach: ["forearm"] } } }, /pose a: reach takes legs and arms/);
    fails(
      { poses: { a: { hold: { heel_r: { prop: "floor" } }, reach: ["thigh_r"] } } },
      /pose a: thigh_r reaches, so heel_r and ball_r need a hold/,
    );
    expect(() => opened({ poses: { a: { reach: ["thigh_r"] } } })).not.toThrow();
    fails({ poses: { a: { use: { drives: { femur: 1 } } } } }, /pose a: use: 'femur' is no muscle/);
    const keys = [0, 1].map((time) => ({ time, pose: "stand" }));
    const twice = { use: { drives: { soleus: 1 }, holds: { soleus_r: 0.5 } } };
    fails({ clips: { c: { keys, ...twice } } }, /clip c: use: 'soleus_r' is there twice/);
    const idle = { use: { drives: { soleus: 1 } }, effort: { gluteus_maximus: [10, 80] } };
    fails({ clips: { c: { keys, ...idle } } }, /clip c: effort: 'gluteus_maximus' is not in `use`/);
    fails(
      {
        clips: {
          c: {
            keys: [
              { time: 0, pose: "stand" },
              { time: 1, pose: "x" },
            ],
          },
        },
      },
      /clip c: no pose 'x' at 1 s/,
    );
    fails(
      {
        clips: {
          c: {
            setup: "gym",
            keys: [
              { time: 0, pose: "stand" },
              { time: 1, pose: "stand" },
            ],
          },
        },
      },
      /no setup/,
    );
  });

  it("saves the own pose into the file and opens it again with every pose and clip as before", () => {
    const first = opened(MINE);
    const props = MINE.setups!.box_step.props;
    const own: Own = {
      angles: rig.anglesOf(fromRotations(rig, first.poses.on_box.rotations)),
      setup: "box_step",
      hold: holds.describe(holds.targets(first.poses.on_box.hold!).filter((h) => h.target !== "pin") as never),
      reach: [],
    };
    const name = unused((n) => !!MINE.poses?.[n], "on_box");
    expect(name).toBe("on_box_2");
    const text = formatFile(withPose(MINE, name, own, props));
    const again = opened(JSON.parse(text));
    expect(again.file.poses![name].hold).toEqual(MINE.poses!.on_box.hold);
    for (const pose of Object.keys(MINE.poses!)) expect(again.poses[pose], pose).toEqual(first.poses[pose]);
    expect(again.clips).toEqual(first.clips);
    const worst = Math.max(
      ...rig.joints.map((j) =>
        degrees(quat(again.poses[name].rotations[j.name]), quat(first.poses.on_box.rotations[j.name])),
      ),
    );
    expect(worst).toBeLessThan(0.02);
    expect(metres(again.poses[name].rootTranslation, first.poses.on_box.rootTranslation)).toBeLessThan(0.001);
  });

  it("plays a clip of the file as playClip does with the poses resolved", () => {
    const file = opened(MINE);
    const resolved: MotionFile = {
      poses: Object.fromEntries(
        ["squat_stand", "squat_50", "low"].map((p) => {
          const spec = based(examples!.poses!, MINE.poses!, p);
          return [p, { hold: spec.hold, reach: spec.reach, angles: spelled(rig, meta!, spec) }];
        }),
      ),
      clips: MINE.clips,
    };
    const played = playClip(rig, holds, meta!, resolved, "sink");
    expect(file.clips[0].frames.rootTranslation).toEqual(played.rootTranslation);
  });
});

describe("saving the own pose", () => {
  const props = MINE.setups!.box_step.props;
  const bar = {
    id: "bar",
    kind: "cylinder" as const,
    at: [0, 2.3, 0] as Vec3,
    axis: "x" as const,
    radius: 0.014,
    length: 1.2,
  };

  it("writes holds as a motion file does: floor, props by face or place, pins, and twins as one", () => {
    const plane = (prop: string, point: Vec3, normal: Vec3) => ({ kind: "plane" as const, prop, point, normal });
    expect(
      holdSpec(
        {
          heel_r: plane("floor", [0, 0, 0], [0, 1, 0]),
          heel_l: plane("floor", [0, 0, 0], [0, 1, 0]),
          ball_r: plane("step", [0.1, 0.2, 0.3], [0, 1, 0]),
          ball_l: plane("step", [0.1, 0.1, 0.45], [0, 0, 1]),
          palm_r: { kind: "line", prop: "bar", point: [0, 2.3, 0], axis: [1, 0, 0] },
          palm_l: { kind: "point", prop: "bar", point: [0.25004, 2.3, 0] },
          back: { kind: "point", point: [0, 1, -0.2] },
        },
        [...props, bar],
      ),
    ).toEqual({
      heel: { prop: "floor" },
      ball_r: { prop: "step" },
      ball_l: { prop: "step", face: "front" },
      palm_r: { prop: "bar" },
      palm_l: { prop: "bar", at: 0.25 },
      back: { pin: true },
    });
  });

  it("writes the hold and reach of an own pose, saved and copied, as the targets the runtime reads back", () => {
    const ring = (id: string, x: number): PropSpec => ({
      id,
      kind: "ring",
      at: [x, 2.5, 0],
      strap: 0.9,
      radius: 0.12,
      tube: 0.015,
    });
    const stage = [...props, bar, ring("ring_a", 0.3), ring("ring_b", -0.3)];
    const names = ["heel", "ball", "palm", "fist", "hand", "knee", "elbow"].flatMap((n) => [`${n}_r`, `${n}_l`]);
    const anchors = {
      ...Object.fromEntries(names.map((n) => [n, { joint: n, region: [], along: [1, 0, 0] }])),
      back: { region: [] },
    } as Meta["anchors"];
    const joints = { index: new Map(["thigh_r", "thigh_l", "upper_arm_r", "upper_arm_l"].map((n, i) => [n, i])) };
    const written: HoldSpec = {
      heel: { prop: "floor" },
      ball_r: { prop: "step", face: "front" },
      ball_l: { prop: "step" },
      back: { prop: "step", face: "back" },
      palm_r: { prop: "bar" },
      palm_l: { prop: "bar", at: 0.15 },
      fist_r: { prop: "ring_a", swing: [0.1, -0.2], tilt: 15 },
      fist_l: { prop: "ring_b" },
      hand: { pin: true },
      elbow_r: { anchor: "knee_r" },
    };
    const hold = holdOf(written, stage, anchors);
    expect(holdSpec(hold, stage)).toEqual(written);
    expect(() => holdSpec({ x: { kind: "plane", prop: "gone", point: [0, 0, 0], normal: [0, 1, 0] } }, [])).toThrow(
      /no prop gone/,
    );

    const kept = Object.entries(hold).filter(([, target]) => target.kind !== "body");
    const keptHold = Object.fromEntries(kept) as Hold;
    const own = Object.fromEntries(
      kept.map(([anchor, target]) => [
        anchor,
        target.kind === "pin" ? { kind: "point", point: [0.3, 1, 0.2] } : target,
      ]),
    ) as SavedHold;
    const { elbow_r: _, ...spec } = written;
    const reach = ["thigh_r", "thigh_l", "upper_arm_r", "upper_arm_l"];
    const pose = {
      angles: { thigh_r: { flexion: 61.234, abduction: -2 }, root: { flexion: 0.004 } },
      setup: "stage",
      hold: own,
      reach,
    };

    const saved = JSON.parse(formatFile(withPose(null, "p", pose, stage))).poses.p;
    expect(saved).toEqual({
      setup: "stage",
      hold: spec,
      reach: ["thigh", "upper_arm"],
      angles: { thigh_r: { flexion: 61.23, abduction: -2 } },
    });
    expect(holdOf(saved.hold, stage, anchors)).toEqual(keptHold);
    expect(reachOf(saved.reach, joints)).toEqual(reach);

    const text = poseSpec("p", pose.angles, { setup: pose.setup, hold: own, props: stage, reach });
    const copied = Object.fromEntries(
      [...text.matchAll(/^ {4}(\w+): (.*)$/gm)].map(([, entry, value]) => [entry, readFlow(value)]),
    ) as Record<string, unknown>;
    const full = (target: unknown) =>
      target === "pin" ? { pin: true } : typeof target === "string" ? { prop: target } : target;
    expect(copied.setup).toBe(saved.setup);
    expect(copied.reach).toEqual(saved.reach);
    expect(copied.thigh_r).toEqual(saved.angles.thigh_r);
    expect(Object.keys(copied.hold as object)).toEqual(Object.keys(saved.hold));
    expect(Object.fromEntries(Object.entries(copied.hold as object).map(([a, t]) => [a, full(t)]))).toEqual(saved.hold);
  });

  it("adds the own pose by a name of its own, or in the place of the pose it was taken from", () => {
    const own: Own = {
      angles: { root: { flexion: 0.004 }, shin_r: { flexion: 12.3456 } },
      setup: null,
      hold: null,
      reach: [],
    };
    const saved = withPose(MINE, "low", own, []);
    expect(Object.keys(saved.poses!)).toEqual(Object.keys(MINE.poses!));
    expect(saved.poses!.low).toEqual({ angles: { shin_r: { flexion: 12.35 } } });
    expect(saved.clips).toBe(MINE.clips);
    const use = { holds: { soleus: 0.4 } };
    const low = { ...MINE.poses!.low, use };
    expect(withPose({ poses: { low } }, "low", own, []).poses!.low.use).toEqual(use);
    const fresh = unused(() => false, "my_pose");
    expect(withPose(null, fresh, own, []).poses).toEqual({
      my_pose: { angles: { shin_r: { flexion: 12.35 } } },
    });
    const reach = withPose(null, "a", { ...own, reach: ["thigh_r", "thigh_l"] }, []).poses!.a.reach;
    expect(reach).toEqual(["thigh"]);
    expect(withPose(null, "a", { ...own, reach: ["thigh_l"] }, []).poses!.a.reach).toEqual(["thigh_l"]);
  });

  it("writes a file the pipeline reads (tests/test_viewer_files.py reads this one)", async () => {
    const own: Own = {
      angles: {
        root: { flexion: 3.5 },
        thigh: { flexion: 0 },
        thigh_r: { flexion: 61.234, abduction: -2 },
        shin_r: { flexion: 70 },
      },
      setup: "box_step",
      hold: {
        heel_r: { kind: "plane", prop: "step", point: [0.1, 0.2, 0.3], normal: [0, 1, 0] },
        ball_r: { kind: "plane", prop: "step", point: [0.1, 0.2, 0.3], normal: [0, 1, 0] },
        heel_l: { kind: "plane", prop: "floor", point: [0, 0, 0], normal: [0, 1, 0] },
        ball_l: { kind: "plane", prop: "floor", point: [0, 0, 0], normal: [0, 1, 0] },
        flat_palm_r: { kind: "point", point: [0.3, 0.9, 0.2] },
      },
      reach: ["thigh_r", "thigh_l"],
    };
    const name = unused((n) => !!MINE.poses?.[n], "my_pose");
    const text = formatFile(withPose(MINE, name, own, props));
    expect(checked(JSON.parse(text))).toBeDefined();
    await expect(text).toMatchFileSnapshot("../../../tests/data/viewer-saved.motion.json");
  });
});
