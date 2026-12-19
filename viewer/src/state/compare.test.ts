import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { Body } from "../bodies";
import type { Variant } from "../engine/meta";
import type { Picker } from "../engine/pick";
import type { FigureParts } from "./figure.svelte";
import { cellOf, colour, examples, figureParts, meta, stubBrowser, surfaces, viewer } from "./harness";

// The comparison of the sexes (state.svelte.ts): the other body's figure in its pane, following this one's view.
stubBrowser();

const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const FEMALE: Body = { id: "female", metadata: "human-muscle-rig.female.json" };

describe.skipIf(!meta)("the comparison of the sexes", () => {
  const m = meta!;

  // A viewer of the male body, and the female body's figure its comparison loads (`load` may hold it back or fail);
  // `posed`: both with the examples and the surfaces they rest with.
  function pair(load: (parts: FigureParts) => Promise<FigureParts> = async (parts) => parts, posed = false) {
    vi.stubGlobal("requestAnimationFrame", () => 1);
    vi.stubGlobal("cancelAnimationFrame", () => {});
    const data = posed ? { motion: examples!, surface: (name: string) => surfaces![name] } : {};
    const hers = figureParts(m, "full", undefined, { body: FEMALE, ...data });
    const library = posed ? [{ name: "his.json", text: JSON.stringify({ poses: { arch: { angles: { spine_02: { flexion: 10 } } } } }) }] : []; // prettier-ignore
    const his = viewer(m, "full", undefined, {
      body: MALE,
      bodies: [MALE, FEMALE],
      openOther: () => load(hers.parts),
      library,
      ...data,
    });
    his.watch(hers.on);
    return { his, hers, her: () => his.v.beside! };
  }

  // how often each model's picker was let go
  const disposed = (pickers: Record<Variant, Picker>) => [pickers.full, pickers.lite].map((p) => vi.mocked(p.dispose).mock.calls.length); // prettier-ignore

  it("draws the other body's figure in the second pane in this view, and lets it go when left", async () => {
    const { his, hers, her } = pair();
    await his.v.setCompareBodies(true);
    expect([
      his.v.compareBodies,
      his.v.partnerLoading,
      his.v.partnerLacks,
      his.v.paneUses.findIndex((u) => u.own),
    ]).toEqual([true, false, false, 0]);
    expect(his.touched.fits).toHaveLength(1); // backed off for the narrower pane, as the comparison of the models does
    expect(her().pose).toBe(his.v.figure.pose);
    his.v.render();
    expect(his.touched.drawn.slice(-2).map((d) => [d.pane, d.figures, d.others])).toEqual([
      [0, ["full"], []],
      [1, [], ["full"]], // each pane draws its body's figure only
    ]);
    const shown = (o: object) => (o as { visible: boolean }).visible;
    expect(Object.values(her().models).some((f) => shown(f!.scene))).toBe(false); // in its pane only
    expect([disposed(hers.pickers), disposed(his.pickers)]).toEqual([[0, 0], [0, 0]]); // prettier-ignore
    await his.v.setCompareBodies(false);
    expect([his.v.compareBodies, his.v.beside]).toEqual([false, null]);
    expect([disposed(hers.pickers), disposed(his.pickers)]).toEqual([
      [1, 1],
      [0, 0],
    ]); // hers go with her figure // prettier-ignore
  });

  it("lets go of the bone texture of the other body's skeleton when left", async () => {
    const { his, hers } = pair();
    const mesh = new THREE.SkinnedMesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial());
    mesh.bind(new THREE.Skeleton([new THREE.Bone()]));
    hers.figures.full.scene.add(mesh);
    const dispose = vi.spyOn(mesh.skeleton, "dispose");
    await his.v.setCompareBodies(true);
    expect(dispose).not.toHaveBeenCalled();
    await his.v.setCompareBodies(false);
    expect(dispose).toHaveBeenCalledOnce();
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
        expect(his.v.partnerLacks).toBe(lacks);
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
    expect([failing.his.v.compareBodies, failing.his.v.partnerLoading]).toEqual([false, false]);
    let loaded!: () => void;
    const { his } = pair((parts) => new Promise((done) => (loaded = () => done(parts))));
    const entering = his.v.setCompareBodies(true);
    await his.v.setCompareBodies(false);
    loaded();
    await entering;
    expect([his.v.compareBodies, his.v.beside]).toEqual([false, null]);
  });
});
