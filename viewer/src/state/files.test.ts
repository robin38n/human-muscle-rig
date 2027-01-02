import { deflateRawSync } from "node:zlib";
import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { type DebugState, nameOf } from "../debug";
import type { MotionFile, PropSpec, Vec3 } from "../engine/meta";
import type { Viewer } from "../state.svelte";
import { readLibrary } from "./files";
import { FEMALE, bone, examples, meta, rebuilt, running, stubBrowser, surfaces, viewer } from "./harness";

stubBrowser();

it("reads the library's files, telling how many are there, and says so where one of them cannot be read", async () => {
  let [dropped, lost] = ["", ""];
  vi.stubGlobal("fetch", async (url: string) => {
    if (url === dropped) throw new TypeError("Failed to fetch");
    if (url === lost) return { ok: false, status: 404 };
    return { ok: true, json: async () => ({ files: ["a.json", "b.json"] }), text: async () => url };
  });
  const shares: number[] = [];
  expect(await readLibrary("./l/", (share) => shares.push(share))).toMatchObject([
    { name: "a.json", text: "./l/a.json" },
    { name: "b.json", text: "./l/b.json" },
  ]);
  expect(shares).toEqual([0.5, 1]);
  dropped = "./l/b.json";
  await expect(readLibrary("./l/")).rejects.toThrow("Failed to fetch");
  [dropped, lost] = ["", "./l/a.json"];
  await expect(readLibrary("./l/")).rejects.toThrow("a.json not found (404)");
  lost = "./l/index.json";
  expect(await readLibrary("./l/")).toEqual([]);
});

it("reads the baked frames of the clips the index names, and none where they are missing or broken", async () => {
  const frames = { rotations: { spine: [[0, 0, 0, 1]] }, rootTranslation: [[0, 1, 0]] };
  const answers: Record<string, () => Response> = {
    "./l/index.json": () => Response.json({ files: ["a.json"], baked: { "a.json": ["dip", "lost", "torn"] } }),
    "./l/a.json": () => new Response("{}"),
    "./l/a/dip.json.deflate": () => new Response(deflateRawSync(JSON.stringify(frames))),
    "./l/a/lost.json.deflate": () => new Response(null, { status: 404 }),
    "./l/a/torn.json.deflate": () => new Response("no deflate"),
  };
  const asked: string[] = [];
  vi.stubGlobal("fetch", async (url: string) => (asked.push(url), answers[url]()));
  const [{ baked }] = await readLibrary("./l/");
  expect(await baked!("dip")).toEqual(frames);
  expect([await baked!("lost"), await baked!("torn"), await baked!("unnamed")]).toEqual([null, null, null]);
  expect(asked).not.toContain("./l/a/unnamed.json.deflate");
});

describe.skipIf(!meta || !examples || !surfaces)("motion files and holds", { timeout: 120000 }, () => {
  const m = meta!;
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });
  const FILE: MotionFile = {
    poses: {
      stand: { angles: { root: { rotation: 30 } } },
      low: { base: "squat_bottom", angles: { spine: { flexion: 3 } } },
      boxed: { setup: "step", hold: { heel: { prop: "top" }, ball: { prop: "top" } }, reach: ["thigh"] },
    },
    clips: {
      sink: {
        loop: true,
        keys: [
          { time: 0, pose: "squat_stand" },
          { time: 1, pose: "low" },
        ],
      },
    },
    setups: { step: { props: [{ id: "top", kind: "box", at: [0, 0.1, 0], size: [1, 0.2, 1] }] } },
  };
  const text = JSON.stringify(FILE);
  const world = (v: Viewer) =>
    v.figure.rig.world(v.figure.rig.solve(v.figure.own.angles!), v.figure.own.rootTranslation);
  const at = (v: Viewer, anchor: string) => v.figure.placer.at(v.figure.placer.anchors.get(anchor)!, world(v));
  const metres = (a: THREE.Vector3, b: THREE.Vector3) => a.distanceTo(b);

  it("lists no pose that is only a step of the file's clips, which play it all the same", async () => {
    const { v } = posed();
    const low = { ...FILE.poses!.low, step: true };
    v.figure.motion.openFile(JSON.stringify({ ...FILE, poses: { ...FILE.poses, low } }), "mine.json");
    expect(v.figure.motion.origins[0].poses).toEqual(["file/stand", "file/boxed"]);
    await v.selectClip("file/sink");
    expect(v.figure.opened!.loaded("sink")).toBe(true);
  });

  it("plays a clip by its baked frames, and places them itself where they are not as many as the file asks for", async () => {
    const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), 1);
    const baked = (frames: number) => async () => ({
      rotations: { spine_01: Array.from({ length: frames }, () => turn.toArray()) },
      rootTranslation: Array.from({ length: frames }, (): Vec3 => [0, 0.5, 0]),
    });
    const play = async (frames: number) => {
      const library = [{ name: "mine.json", text, baked: baked(frames) }];
      const { v } = viewer(m, "full", new Map(), { motion: examples!, surface: (n) => surfaces![n], library });
      await v.selectClip("library/mine.json/sink");
      return v.figure.motion.library[0].opened!.clips[0].frames;
    };
    const [taken, placed] = [await play(31), await play(30)];
    const spine = m.joints.findIndex((j) => j.name === "spine_01");
    expect(taken.rootTranslation[30]).toEqual([0, 0.5, 0]);
    expect(taken.rotations[30][spine].angleTo(turn)).toBeLessThan(1e-6);
    expect(taken.rotations[30][spine + 1].angleTo(new THREE.Quaternion())).toBe(0);
    expect(placed.rootTranslation).toHaveLength(31);
    expect(placed.rootTranslation[30]).not.toEqual([0, 0.5, 0]);
  });

  it("lets go of a prop that went with its file as an edit before that is undone", () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    v.selectPose("file/boxed");
    v.setTab("joints");
    v.figure.own.setAngle("spine_02", "flexion", 9);
    expect([v.figure.setup, v.figure.own.heldOn("heel_r")]).toEqual(["step", "top"]);
    v.figure.motion.closeFile();
    while (v.undo()) {
      expect([v.figure.setup, v.figure.own.holds]).toEqual([null, null]);
      expect(v.figure.poseText()).not.toContain("hold");
      v.figure.own.reset();
      expect([v.figure.own.holds, v.figure.own.reach, v.figure.own.edited]).toEqual([null, [], false]);
      v.undo();
    }
  });

  it("resets to the holds it began with once their equipment is there again", () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    v.selectPose("file/boxed");
    v.setTab("joints");
    v.figure.putOn(null);
    expect(v.figure.own.heldOn("heel_r")).toBeNull();
    v.figure.putOn("step");
    v.figure.own.reset();
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.reach]).toEqual(["top", ["thigh_r", "thigh_l"]]);
  });

  it("shows the pose that a step forward chooses again, whatever clip was still being placed", async () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    v.setTab("joints");
    v.figure.own.setAngle("spine_02", "flexion", 9);
    v.setTab("poses");
    v.selectPose("plank");
    v.undo();
    const placing = v.selectClip("file/sink");
    expect([v.figure.loading?.clip, v.redo()]).toEqual(["file/sink", true]);
    await placing;
    expect([v.figure.clip, v.figure.pose, v.figure.loading]).toEqual([null, "plank", null]);
  });

  it("stops at its start a clip that is too short for a second frame, also where it is to repeat", async () => {
    const shown = posed();
    const { v } = shown;
    const keys = [0, 0.01].map((time) => ({ time, pose: "squat_stand" }));
    v.figure.motion.openFile(JSON.stringify({ clips: { blink: { loop: true, keys } } }), "brief.json");
    await v.selectClip("file/blink");
    expect([v.loop, v.playing]).toEqual([true, true]);
    running(shown)(20, 3);
    expect([v.figure.time, v.playing]).toEqual([0, false]);
  });

  it("takes over what the last key of a clip holds, though the clip ends on the frame before it", async () => {
    const { v } = posed();
    const keys = [
      { time: 0, pose: "squat_stand" },
      { time: 0.35, pose: "squat_stand", hold: { heel: { prop: "floor" } }, reach: [] },
    ];
    v.figure.motion.openFile(JSON.stringify({ clips: { settle: { keys } } }), "mine.json");
    await v.selectClip("file/settle");
    v.scrub(v.figure.duration());
    v.setTab("joints");
    expect(v.figure.own.holds!.map((h) => h.anchor.name)).toEqual(["heel_r", "heel_l"]);
    expect(v.figure.own.reach).toEqual([]);
  });

  it("keeps the file and its equipment where those of another cannot be made", () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    const [opened, group] = [v.figure.opened!, v.figure.setups.get("step")!];
    const broken = { ...opened, setups: { step: [{ id: "top", kind: "box", at: [0, 0, 0] } as unknown as PropSpec] } };
    expect(() => v.figure.open(broken)).toThrow();
    expect([v.figure.opened, v.figure.setups.get("step"), !!group.parent]).toEqual([opened, group, true]);
  });

  const TIED: MotionFile = {
    anchors: { wrist: { joint: "hand", at: [0, 0.1, 0] } },
    poses: { pull: { setup: "tied" } },
    setups: {
      tied: {
        props: [
          { id: "strand", kind: "band", at: [0, 0, 0], anchor: "wrist_r", length: 0.01, longest: 9, radius: 0.005 },
        ],
      },
    },
  };

  it.each(["file/", "library/tied.json/"])("draws a band to a place that its own file names (%s)", (from) => {
    const library = from === "file/" ? [] : [{ name: "tied.json", text: JSON.stringify(TIED) }];
    const { v } = viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name], library });
    if (from === "file/") v.figure.motion.openFile(JSON.stringify(TIED), "tied.json");
    v.selectPose(`${from}pull`);
    v.figure.placeEquipment();
    const strand = v.figure.setups.get("tied")!.getObjectByName("band")!;
    expect([strand.visible, strand.scale.y]).toEqual([true, expect.closeTo(0.1, 9)]);
  });

  it("takes the skin of a place from the file that is open, and keeps it while the place stays the same", () => {
    const { v } = posed();
    const points = (region: string) => {
      v.figure.motion.openFile(JSON.stringify({ anchors: { spot: { region: [region] } } }), "mine.json");
      return v.figure.skin("spot");
    };
    const [all, head] = [points("root"), points("head")];
    expect([all.positions.length > 0, head.positions.length]).toEqual([true, 0]);
    expect(points("head")).toBe(head);
  });

  it("leaves nothing on the card of the clips and the equipment of a file that is closed", async () => {
    const { v, figures } = posed();
    for (const name of ["mine.json", "yours.json"]) {
      v.figure.motion.openFile(text, name);
      await v.selectClip("file/sink");
      const clip = figures.full.clips.get("file/sink")!;
      const [top] = v.figure.setups.get("step")!.children[0].children as THREE.Mesh[];
      const [played, freed] = [() => figures.full.mixer.existingAction(clip), vi.fn()];
      top.geometry.addEventListener("dispose", freed);
      expect([!!played(), freed.mock.calls.length]).toEqual([true, 0]);
      v.figure.motion.closeFile();
      expect([!!played(), freed.mock.calls.length]).toEqual([false, 1]);
    }
  });

  it("shows the poses and clips of a file opened beside the examples, each by a key that names the file", async () => {
    const { v, figures } = posed();
    v.figure.motion.openFile(text, "mine.json");
    expect(v.figure.opened!.name).toBe("mine.json");
    const mine = ["file/stand", "file/low", "file/boxed"];
    expect(Object.keys(v.figure.poses)).toEqual(Object.keys(m.poses).concat(mine));
    expect(v.figure.poses["file/stand"]).toBe(v.figure.opened!.poses.stand);
    expect(v.figure.poses.stand).toBe(m.poses.stand);
    expect(v.figure.motion.origins.map((o) => [o.id, o.name, o.poses])).toEqual([
      ["file", "mine.json", mine],
      ["examples", "", Object.keys(m.poses)],
    ]);
    expect(Object.keys(v.figure.clips)).toEqual(["file/sink", ...m.clips.map((c) => c.name)]);
    expect([...figures.full.clips.keys(), ...figures.lite.clips.keys()]).not.toContain("file/sink");
    expect(v.figure.pose).toBe("stand");
    v.selectPose("file/stand");
    expect(figures.full.root.quaternion.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.4);
    await v.selectClip("file/sink");
    expect(v.figure.opened!.loaded("sink")).toBe(true);
    v.scrub(1);
    expect(v.figure.time).toBe(1);
    expect(figures.lite.clips.get("file/sink")!.duration).toBe(1);
    expect(bone(figures.full, "shin_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(1.5);
    v.selectPose("file/boxed");
    expect(v.figure.setup).toBe("step");
    v.figure.motion.closeFile();
    expect([v.figure.opened, v.figure.pose, v.figure.setup]).toEqual([null, "stand", null]);
    expect(Object.keys(v.figure.poses)).toEqual(Object.keys(m.poses));
    expect(figures.full.clips.has("file/sink")).toBe(false);
  });

  it("keeps what it shows where a file cannot be opened, and says why", () => {
    const { v } = posed();
    v.selectPose("plank");
    expect(() => v.figure.motion.openFile("{poses: 1}", "a.json")).toThrow(/not JSON/);
    expect(() => v.figure.motion.openFile('{"poses": {"a": {"angels": {}}}}', "a.json")).toThrow(
      /poses\/a: unknown entry 'angels'/,
    );
    expect(() => v.figure.motion.openFile('{"poses": {"a": {"base": "b"}}}', "a.json")).toThrow(
      /pose a: base 'b' does not exist/,
    );
    expect([v.figure.opened, v.figure.pose]).toEqual([null, "plank"]);
  });

  it("opens a file on the body it is written on, and marks what it saves there", () => {
    const hers = JSON.stringify({ body: "female", ...FILE });
    const { v } = posed();
    expect(() => v.figure.motion.openFile(hers, "hers.json")).toThrow(
      "written on the female body, shown is the male one",
    );
    v.setTab("joints");
    expect("body" in JSON.parse(v.figure.motion.saveFile().text)).toBe(false);
    const library = [
      { name: "his.json", text },
      { name: "hers.json", text: hers },
    ];
    const shown = { body: FEMALE, motion: examples!, surface: (name: string) => surfaces![name], library };
    const { v: her } = viewer(m, "full", new Map(), shown);
    expect(her.figure.motion.library.map((s) => s.problem)).toEqual([
      "written on the male body, shown is the female one",
      "",
    ]);
    expect(() => her.figure.motion.openFile(text, "his.json")).toThrow("written on the male body");
    her.figure.motion.openFile(hers, "hers.json");
    her.selectPose("file/low");
    her.setTab("joints");
    expect(JSON.parse(her.figure.motion.saveFile().text)).toMatchObject({ body: "female", clips: FILE.clips });
  });

  it("saves the own pose into the file, in the place of the file's pose it was taken from, else as a new one", () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    v.selectPose("file/low");
    v.setTab("joints");
    v.figure.own.setAngle("spine_02", "flexion", 9);
    const first = v.figure.motion.saveFile();
    expect(first.name).toBe("mine.json");
    const saved = JSON.parse(first.text) as MotionFile;
    expect(Object.keys(saved.poses!)).toEqual(Object.keys(FILE.poses!));
    expect(saved.poses!.low.angles!.spine_02.flexion).toBe(9);
    expect(saved.poses!.low.reach).toEqual(["thigh"]);
    expect(saved.poses!.low.hold).toEqual({ heel: { prop: "floor" }, ball: { prop: "floor" } });
    expect(saved.clips).toEqual(FILE.clips);
    expect(v.figure.opened!.file).toEqual(saved);
    expect(v.figure.own.angles).not.toBeNull();
    v.figure.own.setAngle("spine_02", "flexion", 12);
    expect(Object.keys(JSON.parse(v.figure.motion.saveFile().text).poses)).toEqual(Object.keys(FILE.poses!));
    v.selectPose("plank");
    v.setTab("anatomy");
    v.setTab("joints");
    const third = JSON.parse(v.figure.motion.saveFile().text) as MotionFile;
    expect(third.poses!.my_pose.hold).toEqual({ flat_palm: { prop: "floor" }, ball: { prop: "floor" } });
  });

  it("saves an own pose without a file as a file of its own", () => {
    const { v } = posed();
    v.figure.own.start({ upper_arm_r: { flexion: 40 } }, v.figure.own.rootTranslation, { place: true });
    const { name, text: saved } = v.figure.motion.saveFile();
    expect(name).toBe("my-poses.json");
    expect(JSON.parse(saved)).toEqual({ poses: { my_pose: { angles: { upper_arm_r: { flexion: 40 } } } } });
    expect(v.figure.opened!.name).toBe("my-poses.json");
  });

  it("saves the arms that reach as upper_arm, and a state rebuilds them", () => {
    const { v } = posed();
    v.selectPose("pike");
    v.setTab("joints");
    v.figure.own.setAngle("forearm_l", "flexion", (v.figure.own.angles!.forearm_l?.flexion ?? 0) + 2);
    expect(JSON.parse(v.figure.motion.saveFile().text).poses.my_pose.reach).toEqual(["upper_arm"]);
    v.figure.own.setReach("upper_arm_l", false);
    expect(JSON.parse(v.figure.motion.saveFile().text).poses.my_pose.reach).toEqual(["upper_arm_r"]);
    v.figure.own.setReach("upper_arm_l", true);
    const state = v.state();
    expect(state.reach).toEqual(["upper_arm_r", "upper_arm_l"]);
    const other = posed().v;
    other.setState(state);
    expect(other.figure.own.reach).toEqual(["upper_arm_r", "upper_arm_l"]);
    const palm = at(other, "flat_palm_l");
    other.figure.own.setAngle("forearm_l", "flexion", (other.figure.own.angles!.forearm_l?.flexion ?? 0) + 2);
    expect(metres(at(other, "flat_palm_l"), palm)).toBeLessThan(1e-4);
  });

  it("offers the floor, a pin where there is a point and the props of the setup, a box by its nearest face", () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    v.selectPose("file/boxed");
    v.setTab("joints");
    expect(v.figure.holdChoices("palm_r")).toEqual(["floor", "pin", "top"]);
    expect(v.figure.holdChoices("back")).toEqual(["floor", "top"]);
    expect(v.figure.own.heldOn("heel_r")).toBe("top");
    v.figure.setHold("flat_palm_r", "pin");
    const pin = v.figure.own.holds!.find((h) => h.anchor.name === "flat_palm_r")!.target;
    expect([pin.kind, pin.prop]).toEqual(["point", undefined]);
    v.figure.setHold("knee_l", "top");
    const face = v.figure.own.holds!.find((h) => h.anchor.name === "knee_l")!.target;
    expect([face.kind, face.prop, face.direction!.toArray()]).toEqual(["plane", "top", [0, 1, 0]]);
    expect(() => v.figure.setHold("back", "pin")).toThrow(/back cannot be held on pin/);
  });

  it("records the file, the holds and the legs that reach, and a state rebuilds them", () => {
    const { v } = posed();
    v.figure.motion.openFile(text, "mine.json");
    v.selectPose("file/low");
    v.setTab("joints");
    v.figure.own.setAngle("spine_02", "flexion", 9);
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.file).toEqual({ name: "mine.json", motion: FILE });
    expect(state.useFrom).toEqual({ kind: "pose", name: "file/low" });
    expect(state.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(Object.keys(state.hold!)).toEqual(["heel_r", "heel_l", "ball_r", "ball_l"]);

    const other = posed().v;
    other.setState(state);
    expect(other.figure.opened!.file).toEqual(FILE);
    expect(other.figure.own.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(JSON.parse(other.stateText())).toEqual(rebuilt(state));
    const feet = ["heel_r", "ball_l"].map((a) => at(other, a));
    other.figure.own.setAngle("shin_r", "flexion", other.figure.own.angles!.shin_r.flexion + 4);
    ["heel_r", "ball_l"].forEach((a, k) => expect(metres(at(other, a), feet[k]), a).toBeLessThan(1e-4));
    other.setState({ pose: "plank" });
    expect(other.figure.opened).not.toBeNull();
  });
});

describe.skipIf(!meta || !examples || !surfaces)("starting points and the library", { timeout: 120000 }, () => {
  const m = meta!;
  const SHELF: MotionFile = {
    poses: {
      reach_up: { base: "stand", angles: { upper_arm: { flexion: 150 } } },
      stand: { angles: { root: { rotation: 30 } } },
      boxed: { setup: "crate", hold: { heel: { prop: "top" }, ball: { prop: "top" } }, reach: ["thigh"] },
    },
    clips: {
      reach: {
        loop: true,
        keys: [
          { time: 0, pose: "stand" },
          { time: 1, pose: "reach_up" },
        ],
      },
    },
    setups: {
      crate: { props: [{ id: "top", kind: "box", at: [0, 0.1, 0], size: [1, 0.2, 1], finish: "wood", edge: 0.01 }] },
    },
  };
  const library = [
    { name: "shelf.json", text: JSON.stringify(SHELF) },
    { name: "broken.json", text: "{poses" },
  ];
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });
  const shelved = () =>
    viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name], library });

  it("takes a pose over as the own pose to edit, with its holds, from any tab", () => {
    const { v } = shelved();
    v.startFrom("plank");
    expect(v.tab).toBe("anatomy");
    expect([v.figure.pose, v.figure.useFrom]).toEqual([null, { kind: "pose", name: "plank" }]);
    expect(v.figure.own.holds!.map((h) => h.anchor.name)).toEqual(["flat_palm_r", "flat_palm_l", "ball_r", "ball_l"]);
    v.setTab("joints");
    v.startFrom("squat_stand");
    expect(v.figure.own.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(v.figure.own.edited).toBe(false);
  });

  const REACH = "library/shelf.json/reach";
  const BOXED = "library/shelf.json/boxed";
  const MINE = { poses: { stand: { angles: { root: { rotation: -40 } } } } };

  it("lists every pose and clip of a library file by a key that names the file, and one that cannot be shown", async () => {
    const { v, figures } = shelved();
    expect(v.figure.motion.origins).toEqual([
      {
        id: "library/shelf.json",
        name: "shelf.json",
        problem: "",
        poses: ["reach_up", "stand", "boxed"].map((pose) => "library/shelf.json/" + pose),
        clips: [REACH],
        hung: [],
      },
      {
        id: "library/broken.json",
        name: "broken.json",
        problem: expect.stringMatching(/^not JSON/),
        poses: [],
        clips: [],
        hung: [],
      },
      {
        id: "examples",
        name: "",
        problem: "",
        poses: Object.keys(m.poses).filter((pose) => pose !== "stand"),
        clips: m.clips.map((c) => c.name),
        hung: [],
      },
    ]);
    expect(v.figure.poses.stand).toBe(m.poses.stand);
    expect(Object.keys(v.figure.clips)).toEqual([REACH, ...m.clips.map((c) => c.name)]);
    expect(v.figure.clips[REACH]).toMatchObject({ name: "reach", duration: 1, loop: true });
    expect(figures.full.clips.has(REACH) || figures.lite.clips.has(REACH)).toBe(false);
    expect(v.figure.motion.setupNames).toEqual([...Object.keys(m.setups), "crate"]);
    v.selectPose(BOXED);
    expect(v.figure.setup).toBe("crate");
    await v.selectClip(REACH);
    expect(figures.full.clips.has(REACH) && figures.lite.clips.has(REACH)).toBe(true);
    v.scrub(1);
    expect(bone(figures.full, "upper_arm_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(2);
    v.figure.motion.openFile(JSON.stringify({ poses: { boxed: { angles: { spine: { flexion: 10 } } } } }), "mine.json");
    expect(v.figure.motion.origins.map((o) => o.poses.filter((key) => key.endsWith("/boxed")))).toEqual([
      ["file/boxed"],
      [BOXED],
      [],
      [],
    ]);
    expect(v.figure.poses["file/boxed"]).toBe(v.figure.opened!.poses.boxed);
    expect(v.figure.poses[BOXED].setup).toBe("crate");
  });

  it("lists what a flat library holds among the examples, and by itself only a file that cannot be shown", () => {
    const flat = library.map((file) => ({ ...file, flat: true }));
    const { v } = viewer(m, "full", new Map(), {
      motion: examples!,
      surface: (name) => surfaces![name],
      library: flat,
    });
    const [broken, examplesToo, ...more] = v.figure.motion.origins;
    expect([broken.id, more]).toEqual(["library/broken.json", []]);
    expect(examplesToo).toEqual({
      id: "examples",
      name: "",
      problem: "",
      poses: [
        ...["reach_up", "stand", "boxed"].map((pose) => "library/shelf.json/" + pose),
        ...Object.keys(m.poses).filter((pose) => pose !== "stand"),
      ],
      clips: [REACH, ...m.clips.map((c) => c.name)],
      hung: [],
      mixed: true,
    });
  });

  it("shows the pose chosen where an example, a library file and the open file have its name, and saves that one", () => {
    const { v, figures } = shelved();
    v.figure.motion.openFile(JSON.stringify(MINE), "mine.json");
    const stands = v.figure.motion.origins.map((o) => o.poses.filter((key) => nameOf(key) === "stand"));
    expect(stands).toEqual([["file/stand"], ["library/shelf.json/stand"], [], []]);
    const turn = (key: string) => {
      v.selectPose(key);
      expect(v.figure.pose).toBe(key);
      return Math.round(THREE.MathUtils.radToDeg(figures.full.root.quaternion.angleTo(new THREE.Quaternion())));
    };
    expect(["file/stand", "library/shelf.json/stand", "stand"].map(turn)).toEqual([40, 30, 0]);
    v.setTab("joints");
    v.startFrom("library/shelf.json/stand");
    expect(v.figure.useFrom).toEqual({ kind: "pose", name: "library/shelf.json/stand" });
    let saved = JSON.parse(v.figure.motion.saveFile().text) as MotionFile;
    expect([saved.poses!.stand.angles, saved.poses!.my_pose.angles]).toEqual([
      { root: { rotation: -40 } },
      { root: { rotation: 30 } },
    ]);
    v.startFrom("file/stand");
    v.figure.own.setAngle("spine_02", "flexion", 5);
    saved = JSON.parse(v.figure.motion.saveFile().text) as MotionFile;
    expect(saved.poses!.stand.angles).toEqual({ root: { rotation: -40 }, spine_02: { flexion: 5 } });
    expect(saved.poses!.my_pose.angles).toEqual({ root: { rotation: 30 } });
  });

  it("makes a clip from the one chosen where the library and the examples have its name, and saves that one", () => {
    const squat = { ...SHELF, clips: { squat: SHELF.clips!.reach } };
    const { v } = viewer(m, "full", new Map(), {
      motion: examples!,
      surface: (name) => surfaces![name],
      library: [{ name: "shelf.json", text: JSON.stringify(squat) }],
    });
    const squats = v.figure.motion.origins.map((o) => o.clips.filter((key) => nameOf(key) === "squat"));
    expect(squats).toEqual([["library/shelf.json/squat"], []]);
    v.maker.makeClip("library/shelf.json/squat");
    expect([v.maker.making!.name, v.maker.making!.clip]).toEqual(["squat", SHELF.clips!.reach]);
    expect(JSON.parse(v.figure.motion.saveFile().text).clips.squat).toEqual(SHELF.clips!.reach);
    v.maker.endClip();
    v.figure.motion.closeFile();
    v.maker.makeClip("squat");
    expect(v.maker.making!.clip).toBe(examples!.clips!.squat);
    expect(JSON.parse(v.figure.motion.saveFile().text).clips.squat).toEqual(examples!.clips!.squat);
  });

  it("records where the pose or clip shown comes from, and reads a name alone as before", async () => {
    const { v } = shelved();
    v.selectPose("library/shelf.json/stand");
    expect(v.state().pose).toBe("library/shelf.json/stand");
    const other = shelved().v;
    await other.setState(v.state());
    expect(other.figure.pose).toBe("library/shelf.json/stand");
    v.figure.motion.openFile(JSON.stringify(MINE), "mine.json");
    v.selectPose("stand");
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.pose).toBe("examples/stand");
    await other.setState(state);
    expect([other.figure.opened?.name, other.figure.pose]).toEqual(["mine.json", "stand"]);
    expect(JSON.parse(other.stateText())).toEqual(rebuilt(state));
    await other.setState({ pose: "stand" });
    expect(other.figure.pose).toBe("file/stand");
    await other.setState({ pose: "reach_up" });
    expect(other.figure.pose).toBe("library/shelf.json/reach_up");
    await other.setState({ clip: { name: "reach", time: 0.5 } });
    expect([other.figure.clip, other.figure.time]).toEqual([REACH, 0.5]);
    await other.setState({ clip: null, pose: "squat_stand" });
    expect(other.figure.pose).toBe("squat_stand");
    other.figure.motion.closeFile();
    await other.setPose({ pose: "stand" });
    expect(other.figure.pose).toBe("stand");
  });

  it("places a library clip's frames when it is first played, and at once when played again", async () => {
    const { v } = shelved();
    const shelf = v.figure.motion.library[0].opened!;
    expect([v.figure.loading, shelf.loaded("reach")]).toEqual([null, false]);
    const played = v.selectClip(REACH);
    expect(v.figure.loading).toMatchObject({ clip: REACH });
    expect(v.figure.clip).toBeNull();
    await played;
    expect([v.figure.loading, v.figure.clip, v.playing, shelf.loaded("reach")]).toEqual([null, REACH, true, true]);
    v.closeClip();
    const again = v.selectClip(REACH);
    expect([v.figure.loading, v.figure.clip]).toEqual([null, REACH]);
    await again;
  });

  it("drops the placing of a clip's frames for a pick meanwhile", async () => {
    const { v } = shelved();
    const played = v.selectClip(REACH);
    v.selectPose(BOXED);
    await played;
    expect([v.figure.loading, v.figure.clip, v.figure.pose]).toEqual([null, null, BOXED]);
  });

  it("lists a library pose or clip without placing it, and names one that cannot be placed", async () => {
    const hanging: MotionFile = {
      poses: {
        feet_down: {
          base: "chin_up_hang",
          setup: "pullup_bar",
          hold: { palm: { prop: "bar" }, ball: { prop: "floor" } },
          reach: ["upper_arm"],
        },
      },
      clips: {
        down: {
          setup: "pullup_bar",
          keys: [
            { time: 0, pose: "feet_down" },
            { time: 0.1, pose: "feet_down" },
          ],
        },
      },
    };
    const { v } = viewer(m, "full", new Map(), {
      motion: examples!,
      surface: (name) => surfaces![name],
      library: [{ name: "hanging.json", text: JSON.stringify(hanging) }],
    });
    const [pose, clip] = ["library/hanging.json/feet_down", "library/hanging.json/down"];
    expect(v.figure.motion.origins[0]).toMatchObject({ problem: "", poses: [pose], clips: [clip] });
    v.selectPose("plank");
    v.selectPose(pose);
    expect(v.figure.pose).toBe("plank");
    expect(v.figure.failed.poses[pose]).toMatch(/upper_arm_r cannot reach/);
    await v.selectClip(clip);
    expect([v.figure.clip, v.figure.loading]).toEqual([null, null]);
    expect(v.figure.failed.clips[clip]).toMatch(/frame 0\): upper_arm_r cannot reach/);
  });

  it("takes a library pose over and saves it with the setup it stands on", () => {
    const { v } = shelved();
    v.setTab("joints");
    v.startFrom(BOXED);
    expect(v.figure.own.reach).toEqual(["thigh_r", "thigh_l"]);
    const saved = JSON.parse(v.figure.motion.saveFile().text) as MotionFile;
    expect(saved.poses!.my_pose).toMatchObject({ setup: "crate", reach: ["thigh"] });
    expect(saved.setups).toEqual({ crate: SHELF.setups!.crate });
  });

  it("goes on with a library clip, its poses taken along, and saves a file that plays it", () => {
    const { v } = shelved();
    v.maker.makeClip(REACH);
    expect(v.maker.making!.clip).toEqual(SHELF.clips!.reach);
    expect(Object.keys(v.maker.making!.poses)).toEqual(["stand", "reach_up"]);
    const apart = (a: THREE.Quaternion[][], b: THREE.Quaternion[][]) =>
      Math.max(...a.flatMap((frame, f) => frame.map((q, j) => q.angleTo(b[f][j]))));
    expect(
      apart(v.maker.made!.frames.rotations, v.figure.motion.library[0].opened!.clips[0].frames.rotations),
    ).toBeLessThan(1e-6);
    const saved = v.figure.motion.saveFile();
    const file = JSON.parse(saved.text) as MotionFile;
    expect(file.poses!.reach_up.angles!.upper_arm_r.flexion).toBe(150);
    expect(file.poses!.reach_up.base).toBeUndefined();
    const other = posed().v;
    other.figure.motion.openFile(saved.text, saved.name);
    expect(apart(other.figure.opened!.clips[0].frames.rotations, v.maker.made!.frames.rotations)).toBeLessThan(1e-6);
  });

  it("undoes the making of a clip step by step, and brings back one ended unsaved", () => {
    const { v } = shelved();
    v.setTab("joints");
    v.maker.makeClip();
    v.maker.addKey(0);
    v.figure.own.setAngle("spine_02", "flexion", 20);
    v.maker.addKey(1);
    expect(v.maker.making!.clip.keys).toHaveLength(2);
    v.maker.endClip();
    expect(v.maker.making).toBeNull();
    expect(v.undo()).toBe(true);
    expect(v.maker.making!.clip.keys).toHaveLength(2);
    v.undo();
    expect(v.maker.making!.clip.keys).toHaveLength(1);
    v.undo();
    expect(v.figure.own.angles!.spine_02?.flexion ?? 0).not.toBe(20);
    v.undo();
    v.undo();
    expect(v.maker.making).toBeNull();
    v.redo();
    expect(v.maker.making!.clip.keys).toHaveLength(0);
  });

  it("shows a pose the keys step to: an example at once, a library pose once the stepping pauses, only the last", () => {
    vi.useFakeTimers();
    try {
      const { v } = shelved();
      const STAND = "library/shelf.json/stand";
      v.pickPose("plank");
      expect([v.figure.pose, v.figure.placing]).toEqual(["plank", null]);
      v.pickPose(BOXED);
      v.pickPose(STAND);
      expect([v.figure.pose, v.figure.placing]).toEqual(["plank", STAND]);
      vi.advanceTimersByTime(200);
      expect([v.figure.pose, v.figure.placing, v.figure.setup]).toEqual([STAND, null, null]);
      v.pickPose(BOXED);
      vi.advanceTimersByTime(200);
      v.pickPose(STAND);
      expect([v.figure.pose, v.figure.placing]).toEqual([STAND, null]);
      v.pickPose("library/shelf.json/reach_up");
      v.selectPose("plank");
      vi.advanceTimersByTime(200);
      expect([v.figure.pose, v.figure.placing]).toEqual(["plank", null]);
    } finally {
      vi.useRealTimers();
    }
  });
});
