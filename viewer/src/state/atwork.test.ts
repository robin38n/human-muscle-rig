import { describe, expect, it } from "vitest";
import type { MotionFile } from "../engine/meta";
import { roleColor } from "../engine/roles";
import { cellOf, colour, examples, meta, stubBrowser, surfaces, viewer } from "./harness";

// The muscles in use as hard as they work at each moment of a clip that says so (`effort`).
stubBrowser();

const RISE = "library/mine.json/rise";
const FILE: MotionFile = {
  poses: { high: { base: "stand", use: { holds: { soleus: 0.4 } } }, let_go: { base: "stand", use: {} } },
  clips: {
    rise: {
      loop: true,
      keys: [
        { time: 0, pose: "stand" },
        { time: 1, pose: "high" },
      ],
      use: { drives: { soleus: 0.8 }, assists: { rectus_abdominis_r: 0.5 } },
      effort: { soleus_r: [0, 80, 40], soleus_l: [0, 40, 80] },
    },
  },
};

describe.skipIf(!meta || !examples || !surfaces)("the muscles at work over a clip", { timeout: 120000 }, () => {
  if (!meta) return;
  const m = meta;
  const [right, left, abs] = ["soleus_r", "soleus_l", "rectus_abdominis_r"].map((id) => cellOf(m, id));
  const shelved = (motion = examples!) => {
    const library = [{ name: "mine.json", text: JSON.stringify(FILE) }];
    return viewer(m, "full", new Map(), { motion, surface: (name) => surfaces![name], library });
  };
  const at = (intensity: number) => roleColor("drives", intensity, true);

  it("light up as they work, each side for itself, at the time shown", async () => {
    const { v, palette } = shelved();
    v.setUseGiven(true);
    v.setUseShown(true);
    await v.selectClip(RISE);
    const shown = () => [right, left, abs].map((cell) => colour(m, palette, cell));
    v.scrub(0);
    expect(shown()).toEqual([at(0), at(0), roleColor("assists", 0.5, true)]);
    v.scrub(0.5);
    expect(shown().slice(0, 2)).toEqual([at(0.8), at(0.4)]);
    v.scrub(0.75);
    expect(shown().slice(0, 2)).toEqual([at(0.6), at(0.6)]);
    expect([v.figure.atWork, v.figure.use!.drives]).toEqual([true, { soleus_r: 0.8, soleus_l: 0.8 }]); // the legend's
    v.setOtherSide(true);
    v.scrub(0.5);
    expect(shown().slice(0, 2)).toEqual([at(0.4), at(0.8)]);
  });

  it("paint only while they are shown and change", async () => {
    const { v, palette } = shelved();
    await v.selectClip(RISE);
    v.scrub(0);
    const painted = palette.version;
    v.scrub(0.5);
    expect(palette.version).toBe(painted);
    v.setUseGiven(true);
    v.setUseShown(true);
    v.scrub(0.5);
    const once = palette.version;
    v.scrub(0.5);
    expect(palette.version).toBe(once);
    v.scrub(0.6);
    expect(palette.version).toBeGreaterThan(once);
  });

  it("stay as at the frame an own pose was taken over from, which a state keeps", async () => {
    const { v, palette } = shelved();
    v.setUseGiven(true);
    v.setUseShown(true);
    await v.selectClip(RISE);
    v.scrub(0.5);
    v.setTab("joints"); // an own pose now
    expect(v.figure.useFrom).toEqual({ kind: "clip", name: RISE, time: 0.5 });
    expect(colour(m, palette, right)).toEqual(at(0.8));
    const other = shelved();
    await other.v.setState(JSON.parse(JSON.stringify(v.state())));
    expect(colour(m, other.palette, right)).toEqual(at(0.8));
  });

  it("have the colours of a pose where nothing says how they go on, and none where nothing has to work", async () => {
    const { v, palette } = shelved();
    v.setUseGiven(true);
    v.setUseShown(true);
    await v.selectClip(RISE);
    v.selectPose("library/mine.json/high");
    expect(v.figure.atWork).toBe(false);
    expect(colour(m, palette, right)).toEqual(roleColor("holds", 0.4));
    v.selectPose("library/mine.json/let_go");
    expect(v.figure.use).toEqual({}); // known, unlike a pose nothing is said of
    v.selectPose("rest");
    expect(v.figure.use).toBeNull();
  });

  it("of an example come from the examples' motion file", () => {
    // the figures of the harness have one clip, `turn`
    const turn = { name: "turn", duration: 2, loop: true, use: { drives: { soleus_r: 0.8, soleus_l: 0.8 } } };
    const written = { keys: FILE.clips!.rise.keys, use: { drives: { soleus: 0.8 } }, effort: { soleus: [0, 80] } };
    const motion = { ...examples!, clips: { turn: written } };
    const { v, palette } = viewer({ ...m, clips: [turn] }, "full", new Map(), { motion });
    v.setUseGiven(true);
    v.setUseShown(true);
    v.selectClip("turn");
    v.scrub(1);
    expect([v.figure.atWork, colour(m, palette, right), colour(m, palette, left)]).toEqual([true, at(0.4), at(0.4)]);
  });

  it("are not known any more where the clip maker changes a key", () => {
    const { v } = shelved();
    v.maker.makeClip(RISE);
    expect(v.maker.making!.clip.effort).toEqual(FILE.clips!.rise.effort);
    v.maker.setKeyTime(1, 2);
    expect(v.maker.making!.clip).toEqual({
      loop: true,
      use: FILE.clips!.rise.use,
      keys: [
        { time: 0, pose: "stand" },
        { time: 2, pose: "high" },
      ],
    });
  });
});
