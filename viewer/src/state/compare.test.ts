import { describe, expect, it, vi } from "vitest";
import type { Body } from "../bodies";
import { panesOf } from "../engine/panes";
import type { Partner } from "../state.svelte";
import { cellOf, examples, meta, stubBrowser, surfaces, viewer } from "./harness";

// The comparison of the sexes (state.svelte.ts): the other body's viewer over its pane, following this one's view.
stubBrowser();

const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const FEMALE: Body = { id: "female", metadata: "human-muscle-rig.female.json" };

describe.skipIf(!meta)("the comparison of the sexes", () => {
  const m = meta!;

  // A viewer of the male body, and one of the female body that its comparison loads (`load` may hold it back or fail),
  // on a canvas that only keeps where it is laid; `posed`: both with the examples and the surfaces they rest with.
  function pair(load: (partner: Partner) => Promise<Partner> = async (partner) => partner, posed = false) {
    vi.stubGlobal("requestAnimationFrame", () => 1);
    vi.stubGlobal("cancelAnimationFrame", () => {});
    const data = posed ? { motion: examples!, surface: (name: string) => surfaces![name] } : {};
    const hers = viewer(m, "full", undefined, { body: FEMALE, bodies: [MALE, FEMALE], ...data });
    const library = posed ? [{ name: "his.json", text: JSON.stringify({ poses: { arch: { angles: { spine_02: { flexion: 10 } } } } }) }] : []; // prettier-ignore
    const laid = { style: "", remove: vi.fn() };
    const canvas = {
      getAttribute: () => laid.style,
      setAttribute: (_: string, style: string) => (laid.style = style),
      remove: laid.remove,
    } as unknown as HTMLCanvasElement;
    const dispose = vi.spyOn(hers.v, "dispose");
    const his = viewer(m, "full", undefined, {
      body: MALE,
      bodies: [MALE, FEMALE],
      openPartner: () => load({ viewer: hers.v, canvas }),
      library,
      ...data,
    });
    return { his, hers, laid, canvas, dispose };
  }

  it("lays the other body over the second pane in this view, and lets it go when left", async () => {
    const { his, hers, laid, dispose } = pair();
    await his.v.setCompareBodies(true);
    expect([his.v.compareBodies, his.v.partnerLoading, his.v.partnerLacks, his.v.ownPane]).toEqual([
      true,
      false,
      false,
      0,
    ]);
    expect(his.touched.fits).toHaveLength(1); // backed off for the narrower pane, as the comparison of the models does
    const { x, y, width, height } = panesOf(100, 100, true)[1];
    expect(laid.style).toBe(`left: ${x}px; top: ${y}px; width: ${width}px; height: ${height}px`);
    expect(hers.v.pose).toBe(his.v.pose);
    his.v.render();
    expect(his.touched.drawn.slice(-2).map((d) => [d.pane, d.figures])).toEqual([
      [0, ["full"]],
      [1, []], // the other body's pane draws none of this one
    ]);
    await his.v.setCompareBodies(false);
    expect([his.v.compareBodies, laid.remove.mock.calls.length, dispose.mock.calls.length]).toEqual([false, 1, 1]);
  });

  it("compares the two models or the two sexes, never both, and draws the model chosen in both panes", async () => {
    const { his, hers } = pair();
    his.v.setCompare(true);
    await expect(his.v.setCompareBodies(true)).rejects.toThrow(/not both/);
    his.v.setCompare(false);
    await his.v.setCompareBodies(true);
    expect(() => his.v.setCompare(true)).toThrow(/not both/);
    his.v.setVariant("lite");
    his.v.render(); // the other body follows each frame drawn
    await his.v.other!.shown;
    expect(hers.v.variant).toBe("lite");
    his.v.render();
    expect(his.touched.drawn.slice(-2).map((d) => [d.pane, d.figures])).toEqual([
      [0, ["lite"]],
      [1, []],
    ]);
  });

  it("shows on the other body the pose and the highlight of this one", async () => {
    const { his, hers } = pair();
    await his.v.setCompareBodies(true);
    const pose = Object.keys(m.poses).find((p) => p !== his.v.pose)!;
    const cell = cellOf(m, "iliacus_r");
    his.v.selectPose(pose);
    his.v.setHighlight([cell]);
    his.v.render(); // the other body follows each frame drawn
    await his.v.other!.shown;
    expect([hers.v.pose, [...hers.v.highlight]]).toEqual([pose, [cell]]);
  });

  it("plays a clip on the other body at the time of this one", async () => {
    const { his, hers } = pair();
    await his.v.setCompareBodies(true);
    await his.v.setPose({ clip: "turn", time: 0.5 });
    his.v.render(); // the other body follows each frame drawn
    await his.v.other!.shown;
    expect(hers.v.clip).toBe("turn");
    his.v.scrub(1.25);
    his.v.render(); // the other body follows each frame drawn
    expect([hers.v.time, hers.v.playing]).toEqual([1.25, false]);
  });

  // what the file open or the clip being made holds is written on this body: the other one stands as it starts
  it.skipIf(!examples || !surfaces)(
    "shows nothing of the open file or the clip being made beside it, and says so",
    async () => {
      const { his, hers } = pair(undefined, true);
      await his.v.setCompareBodies(true);
      const file = { poses: { lean: { angles: { spine_02: { flexion: 25 } } } }, clips: { sway: { keys: [{ time: 0, pose: "stand" }, { time: 1, pose: "lean" }] } } }; // prettier-ignore
      his.v.openFile(JSON.stringify(file), "mine.json");
      const beside = async (lacks: boolean) => {
        his.v.render(); // the other body follows each frame drawn
        await his.v.other!.shown;
        expect(his.v.partnerLacks).toBe(lacks);
        return [hers.v.pose, hers.v.clip, hers.v.angles];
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
      his.v.makeClip("file/sway");
      await lacks(async () => {
        await his.v.selectClip(his.v.madeKey);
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
    expect([his.touched.picks.length, hers.touched.picks.length]).toEqual([0, 1]);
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
    expect([failing.his.v.compareBodies, failing.his.v.partnerLoading]).toEqual([false, false]);
    let loaded!: () => void;
    const { his, laid, dispose } = pair((partner) => new Promise((done) => (loaded = () => done(partner))));
    const entering = his.v.setCompareBodies(true);
    await his.v.setCompareBodies(false);
    loaded();
    await entering;
    expect([his.v.compareBodies, dispose.mock.calls.length, laid.remove.mock.calls.length]).toEqual([false, 1, 1]);
  });
});
