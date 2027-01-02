import { describe, expect, it, vi } from "vitest";
import type { MotionFile } from "../engine/meta";
import { ROLE_COLORS, roleColor, workColor } from "../engine/roles";
import { cellOf, colour, examples, meta, stubBrowser, surfaces, viewer } from "./harness";

stubBrowser();

const FILE: MotionFile = {
  poses: {
    arm_out: { base: "stand", angles: { upper_arm_r: { abduction: 90 } } },
    leaning: { base: "stand", angles: { pelvis: { flexion: 40 } } },
  },
  clips: {
    lift: {
      keys: [
        { time: 0, pose: "stand" },
        { time: 4, pose: "arm_out" },
      ],
    },
  },
};
const OF = "library/mine.json/";

describe.skipIf(!meta?.work || !examples || !surfaces)("the muscles at work", { timeout: 120000 }, () => {
  if (!meta) return;
  const m = meta;
  const [right, left] = ["deltoid_lateral_r", "deltoid_lateral_l"].map((id) => cellOf(m, id));
  const shelved = () => {
    const library = [{ name: "mine.json", text: JSON.stringify(FILE) }];
    const made = viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name], library });
    made.v.setUseShown(true);
    return made;
  };

  it("show in a pose that no file says anything of, on the side shown", () => {
    const { v, palette } = shelved();
    v.selectPose(`${OF}arm_out`);
    v.figure.arrive();
    const { work, falls } = v.figure.worked!;
    expect(work.deltoid_lateral_r).toBeGreaterThan(2 * work.deltoid_lateral_l);
    expect(falls).toBe(false);
    expect(colour(m, palette, right)).toEqual(workColor(work.deltoid_lateral_r));
    v.setOtherSide(true);
    expect(v.figure.worked!.work.deltoid_lateral_l).toBeCloseTo(work.deltoid_lateral_r, 6);
    expect(colour(m, palette, left)).toEqual(workColor(work.deltoid_lateral_r));
  });

  it("follow an own pose as it is made, on a slow device after a rest", async () => {
    const { v } = shelved();
    v.selectPose("stand");
    v.setTab("joints");
    const before = v.figure.worked!.work.deltoid_lateral_r;
    v.figure.own.start({ upper_arm_r: { abduction: 90 } }, [0, 0, 0]);
    await vi.waitFor(() => expect(v.figure.worked!.work.deltoid_lateral_r).toBeGreaterThan(2 * before));
  });

  it("say where a body would fall", () => {
    const { v } = shelved();
    v.selectPose(`${OF}leaning`);
    expect(v.figure.worked!.falls).toBe(true);
  });

  it("change over a clip, whose moments are worked out once", async () => {
    const { v } = shelved();
    await v.selectClip(`${OF}lift`);
    const at = (time: number) => (v.scrub(time), v.figure.worked!.work.deltoid_lateral_r);
    const [low, high] = [at(0), at(4)];
    expect(high).toBeGreaterThan(2 * low);
    expect(at(2)).toBeGreaterThan(low);
    expect(at(0)).toBe(low);
  });

  it("carry a body that lands at the last key, though the clip ends on the frame before it", async () => {
    const keys = [
      { time: 0, pose: "squat_stand", letGo: ["heel", "ball"] },
      { time: 0.35, pose: "squat_stand" },
    ];
    const { v } = shelved();
    v.figure.motion.openFile(JSON.stringify({ clips: { hop: { keys } } }), "hop.json");
    await v.selectClip("file/hop");
    const flies = (time: number) => (v.scrub(time), v.figure.worked!.flies);
    expect([flies(0.2), flies(v.figure.duration())]).toEqual([true, false]);
  });

  it("leave a muscle blue that is stretched further than it works", () => {
    const { v, palette } = shelved();
    v.setStretchShown(true);
    v.selectPose(m.poses.pancake ? "pancake" : "stand");
    v.figure.arrive();
    const { stretched, worked } = v.figure;
    const both = m.structures.filter((s) => stretched.has(s.cell) && worked!.work[s.id] > 0.05);
    for (const { id, cell } of both) {
      const [far, hard] = [stretched.get(cell)!, worked!.work[id]];
      expect(colour(m, palette, cell), id).toEqual(far > hard ? roleColor("stretched", far) : workColor(hard));
    }
    expect(both.length).toBeGreaterThan(0);
  });

  it("give way to the roles an app gives, and to those of the file where that is chosen", () => {
    const { v, palette } = shelved();
    v.selectPose(`${OF}arm_out`);
    v.figure.arrive();
    v.setRoles({ holds: ["deltoid_lateral_r"] });
    expect(colour(m, palette, right)).toEqual(ROLE_COLORS.holds);
    v.setRoles({});
    v.setUseGiven(true);
    expect([v.figure.worked, v.figure.worksOut]).toEqual([null, false]);
    const other = shelved();
    void other.v.setState(JSON.parse(JSON.stringify(v.state())));
    expect(other.v.useGiven).toBe(true);
  });
});
