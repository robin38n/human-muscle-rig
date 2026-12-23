import { describe, expect, it } from "vitest";
import type { FigureParts } from "./figure.svelte";
import { cellOf, colour, examples, meta, pair as both, stubBrowser, surfaces } from "./harness";

// The comparison of the sexes (state.svelte.ts): the other body's figure in its pane, following this one's view.
stubBrowser();

describe.skipIf(!meta)("the comparison of the sexes", () => {
  const m = meta!;

  function pair(load?: (parts: FigureParts) => Promise<FigureParts>, posed = false) {
    const { his, hers, openOther } = both(m, load, { posed });
    return { his, hers, openOther, her: () => his.v.beside! };
  }

  it("draws the other body's figure in the second pane in this view, and keeps it off stage when left", async () => {
    const { his, hers, her, openOther } = pair();
    await his.v.setCompareBodies(true);
    expect([his.v.compareBodies, his.v.otherLoading, his.v.otherLacks, his.v.paneUses.findIndex((u) => u.own)]).toEqual(
      [true, false, false, 0],
    );
    expect(his.touched.fits).toHaveLength(1); // backed off for the narrower pane, as the comparison of the models does
    expect(her().pose).toBe(his.v.figure.pose);
    his.v.render();
    expect(his.touched.drawn.slice(-2).map((d) => [d.pane, d.figures, d.others])).toEqual([
      [0, ["full"], []],
      [1, [], ["full"]], // each pane draws its body's figure only
    ]);
    const shown = (o: object) => (o as { visible: boolean }).visible;
    expect(Object.values(her().models).some((f) => shown(f!.scene))).toBe(false); // in its pane only
    await his.v.setCompareBodies(false);
    expect([his.v.compareBodies, his.v.beside, hers.on(), hers.figures.full.scene.parent]).toEqual([false, null, [], null]); // prettier-ignore
    await his.v.setCompareBodies(true); // there at once
    expect([his.v.compareBodies, openOther.mock.calls.length]).toEqual([true, 1]);
  });

  it("compares the two models or the two sexes, never both, and draws the model chosen in both panes", async () => {
    const { his, her } = pair();
    his.v.setCompare(true);
    await expect(his.v.setCompareBodies(true)).rejects.toThrow(/not both/);
    his.v.setCompare(false);
    await his.v.setCompareBodies(true);
    expect(() => his.v.setCompare(true)).toThrow(/not both/);
    his.v.setVariant("lite");
    expect(her().variant).toBe("lite");
    his.v.render();
    expect(his.touched.drawn.slice(-2).map((d) => [d.pane, d.figures, d.others])).toEqual([
      [0, ["lite"], []],
      [1, [], ["lite"]],
    ]);
  });

  it("shows on the other body the pose and the highlight of this one", async () => {
    const { his, hers, her } = pair();
    await his.v.setCompareBodies(true);
    const pose = Object.keys(m.poses).find((p) => p !== his.v.figure.pose)!;
    const cell = cellOf(m, "iliacus_r");
    const plain = colour(m, hers.palette, cell);
    his.v.selectPose(pose);
    his.v.setHighlight([cell]);
    his.v.render(); // the other body follows each frame drawn
    await his.v.other!.shown;
    expect(her().pose).toBe(pose);
    expect(colour(m, hers.palette, cell)).not.toEqual(plain); // painted as highlighted on her palette
  });

  it("plays a clip on the other body at the time of this one", async () => {
    const { his, her } = pair();
    await his.v.setCompareBodies(true);
    await his.v.setPose({ clip: "turn", time: 0.5 });
    his.v.render(); // the other body follows each frame drawn
    await his.v.other!.shown;
    expect(her().clip).toBe("turn");
    his.v.scrub(1.25);
    his.v.render(); // the other body follows each frame drawn
    expect(her().time).toBe(1.25);
  });

  // what the file open or the clip being made holds is written on this body: the other one stands as it starts
  it.skipIf(!examples || !surfaces)(
    "shows nothing of the open file or the clip being made beside it, and says so",
    async () => {
      const { his, her } = pair(undefined, true);
      await his.v.setCompareBodies(true);
      const file = { poses: { lean: { angles: { spine_02: { flexion: 25 } } } }, clips: { sway: { keys: [{ time: 0, pose: "stand" }, { time: 1, pose: "lean" }] } } }; // prettier-ignore
      his.v.figure.motion.openFile(JSON.stringify(file), "mine.json");
      const beside = async (lacks: boolean) => {
        his.v.render(); // the other body follows each frame drawn
        await his.v.other!.shown;
        expect(his.v.otherLacks).toBe(lacks);
        return [her().pose, her().clip, her().own.angles];
      };
      // from an example, which both show, to what only this body has
      const lacks = async (show: () => unknown) => {
        his.v.selectPose("plank");
        expect(await beside(false)).toEqual(["plank", null, null]);
        await show();
        expect(await beside(true)).toEqual(["stand", null, null]);
      };
      await lacks(() => his.v.selectPose("file/lean"));
      await lacks(() => his.v.selectPose("library/his.json/arch")); // her library has no file of that name
      await lacks(async () => {
        await his.v.selectClip("file/sway");
        his.v.scrub(0.5);
      });
      his.v.maker.makeClip("file/sway");
      await lacks(async () => {
        await his.v.selectClip(his.v.maker.madeKey);
        his.v.scrub(0.25);
      });
      await his.v.setPose({ clip: "turn", time: 0.5 });
      expect(await beside(false)).toEqual([null, "turn", null]);
    },
  );

  it("picks on the other body in its pane, with the cells of both", async () => {
    const { his, hers } = pair();
    await his.v.setCompareBodies(true);
    const cell = cellOf(m, "iliacus_r");
    hers.hits.full = cell;
    his.click(null, 1);
    expect([...his.v.highlight]).toEqual([cell]);
    expect([his.touched.picks, hers.picks]).toEqual([[], [["full"]]]); // her picker, with her figure alone drawn
  });

  it("is kept in the debug state, which rebuilds it, and gives way to the comparison of the models", async () => {
    const { his } = pair();
    await his.v.setCompareBodies(true);
    const state = his.v.state();
    expect(state.compareBodies).toBe(true);
    await his.v.setCompareBodies(false);
    expect(his.v.state().compareBodies).toBeUndefined();
    await his.v.setState(state);
    expect(his.v.compareBodies).toBe(true);
    await his.v.setState({ compare: true });
    expect([his.v.compareBodies, his.v.compare]).toEqual([false, true]);
  });

  it("leaves when the other body cannot load, and lets go of one that loads after it was left", async () => {
    const failing = pair(async () => {
      throw new Error("no female body is built");
    });
    await expect(failing.his.v.setCompareBodies(true)).rejects.toThrow(/no female body/);
    expect([failing.his.v.compareBodies, failing.his.v.otherLoading]).toEqual([false, false]);
    let loaded!: () => void;
    const { his } = pair((parts) => new Promise((done) => (loaded = () => done(parts))));
    const entering = his.v.setCompareBodies(true);
    await his.v.setCompareBodies(false);
    loaded();
    await entering;
    expect([his.v.compareBodies, his.v.beside]).toEqual([false, null]);
  });
});
