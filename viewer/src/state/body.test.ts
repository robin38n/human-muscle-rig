import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { Mark } from "../debug";
import type { FigureParts } from "./figure.svelte";
import { cellOf, colour, examples, meta, pair, stubBrowser, surfaces } from "./harness";

// Another body in the place of the one shown (Viewer.setBody), on the page as it stands.
stubBrowser();

describe.skipIf(!meta)("another body", () => {
  const m = meta!;
  const RED = [214, 48, 38];

  // a load that ends when told to
  function held() {
    let end!: (error?: Error) => void;
    const load = (parts: FigureParts) =>
      new Promise<FigureParts>((done, fail) => (end = (error) => (error ? fail(error) : done(parts))));
    return { load, end: (error?: Error) => end(error) };
  }

  it("takes the place of the one shown, in its view and its pose", async () => {
    const { his, hers } = pair(m);
    const { v } = his;
    const cell = cellOf(m, "iliacus_r");
    v.setMode("xray", 0.4);
    v.setHighlight([cell]);
    v.setLayers({ bones: false });
    v.selectPose("plank");
    const { camera } = v.state();
    await v.setBody("female");
    expect([v.figure.body, v.coming, v.figure.pose, v.mode, v.otherBody]).toEqual(["female", null, "plank", "xray", "male"]); // prettier-ignore
    expect(colour(m, hers.palette, cell)).toEqual(RED);
    expect(hers.figures.full.layers.bones.mesh.visible).toBe(false);
    expect(v.state().camera).toEqual(camera);
    v.render();
    expect(his.touched.drawn.at(-1)).toMatchObject({ pane: 0, figures: [], others: ["full"] });
    hers.hits.full = cell; // a click asks her picker
    v.click(0, 0);
    expect([[...v.highlight], hers.picks]).toEqual([[], [["full"]]]);
  });

  it("leaves the one shown on stage until it is there, and shows what was chosen meanwhile", async () => {
    const { load, end } = held();
    const { his, hers } = pair(m, load);
    const { v } = his;
    const change = v.setBody("female");
    const drawn = () => {
      v.render();
      return his.touched.drawn.at(-1);
    };
    expect([v.coming, v.figure.body]).toEqual(["female", "male"]);
    expect(drawn()).toMatchObject({ figures: ["full"], others: [] });
    v.selectPose("deep_lunge");
    v.setVariant("lite");
    v.setStretchShown(true);
    end();
    await change;
    expect([v.coming, v.figure.body, v.figure.pose, v.figure.variant]).toEqual([null, "female", "deep_lunge", "lite"]);
    expect(drawn()).toMatchObject({ figures: [], others: ["lite"] });
    expect(v.figure.stretched.size).toBeGreaterThan(0);
    expect(hers.figures.full.scene.parent).toBe(hers.figures.lite.scene.parent);
  });

  it("plays the clip on from where it is, and stands still where a pose is shown", async () => {
    const { his } = pair(m);
    const { v } = his;
    await v.selectClip("turn");
    v.figure.applyPose("turn", 1.25);
    await v.setBody("female");
    expect([v.figure.clip, v.figure.time, v.playing]).toEqual(["turn", 1.25, true]);
    v.selectPose("plank");
    await v.setBody("male");
    expect([v.figure.clip, v.figure.pose, v.playing]).toEqual([null, "plank", false]);
  });

  it("is loaded once, kept, and brought beside the other as well", async () => {
    const { his, hers, openOther } = pair(m);
    const { v } = his;
    v.expectOther(); // as its choice opens
    await v.setBody("female");
    const [her, { parent }] = [v.figure, hers.figures.full.scene];
    await v.setBody("male");
    expect([his.figures.full.scene.parent, hers.figures.full.scene.parent]).toEqual([parent, null]);
    await v.setBody("female");
    expect(v.figure).toBe(her);
    await v.setCompareBodies(true);
    v.render();
    expect(his.touched.drawn.slice(-2).map((d) => [d.figures, d.others])).toEqual([
      [["full"], []],
      [[], ["full"]],
    ]); // he first // prettier-ignore
    expect([v.figure, v.beside?.body, openOther.mock.calls.length]).toEqual([her, "male", 1]);
  });

  it("gives way to a later choice", async () => {
    const { load, end } = held();
    const { his, openOther } = pair(m, load);
    const { v } = his;
    const change = v.setBody("female");
    await v.setBody("male"); // no longer wanted
    expect(v.coming).toBeNull();
    const again = v.setBody("female");
    v.cancelLoad(); // the cross of the wait's bar
    const compared = v.setCompareBodies(true);
    end();
    await Promise.all([change, again, compared]);
    expect([v.figure.body, v.compareBodies, v.beside?.body]).toEqual(["male", true, "female"]);
    expect([v.coming, v.otherLoading, openOther.mock.calls.length]).toEqual([null, false, 1]);
  });

  it("comes out of the comparison of the sexes alone, and keeps that of the models", async () => {
    const { his } = pair(m);
    const { v } = his;
    await v.setCompareBodies(true);
    await v.setBody("female");
    expect([v.figure.body, v.layout, v.beside]).toEqual(["female", "one", null]);
    v.setCompare(true);
    await v.setBody("male");
    v.render();
    expect([v.figure.body, v.compare]).toEqual(["male", true]);
    expect(his.touched.drawn.slice(-2).map((d) => [d.figures, d.others])).toEqual([[["full"], []], [["lite"], []]]); // prettier-ignore
    await v.setBody("male"); // the one shown: nothing changes
    expect(v.compare).toBe(true);
  });

  it("does not come where it cannot be loaded, and is tried again when it is chosen again", async () => {
    const { load, end } = held();
    const { his, openOther } = pair(m, load);
    const { v } = his;
    v.expectOther();
    end(new Error("no way there")); // ahead of the choice nobody is told
    await new Promise((done) => setTimeout(done, 0));
    const change = v.setBody("female");
    end(new Error("metadata not found (404)"));
    await expect(change).rejects.toThrow("metadata not found (404)");
    expect([v.figure.body, v.coming]).toEqual(["male", null]);
    const again = v.setBody("female");
    end();
    await again;
    expect([v.figure.body, openOther.mock.calls.length]).toEqual(["female", 3]);
    await expect(v.setBody("other" as never)).rejects.toThrow(/no other body is built/);
  });

  it("highlights and hides nothing that it does not have, and is the one the next visit starts on", async () => {
    const setItem = vi.fn();
    vi.stubGlobal("localStorage", { getItem: () => null, setItem });
    const without = { ...m, structures: m.structures.filter((s) => s.id !== "iliacus_r") };
    const { v } = pair(m, undefined, { hers: without }).his;
    const both = [cellOf(m, "iliacus_r"), cellOf(m, "iliacus_l")];
    v.setHidden(both);
    v.setHighlight(both);
    await v.setBody("female");
    expect([[...v.highlight], [...v.hidden]]).toEqual([[both[1]], [both[1]]]);
    expect(setItem).toHaveBeenCalledWith("hmr.body", "female");
  });

  describe.skipIf(!examples || !surfaces)("and what is written on the one shown", () => {
    const FILE = {
      poses: { lean: { angles: { spine_02: { flexion: 25 } } }, plank: { angles: { neck_01: { flexion: 9 } } } },
      clips: { nod: { keys: [{ time: 0, pose: "lean" }, { time: 2, pose: "plank" }] } }, // prettier-ignore
      setups: { crate: { props: [{ id: "top", kind: "box", at: [0, 0.2, 0.6], size: [0.4, 0.4, 0.4] }] } },
    };
    const lean = (v: { figure: { own: { angles: Record<string, Record<string, number>> | null } } }) =>
      v.figure.own.angles?.spine_02?.flexion;

    it("takes an own pose over, placed anew and open to edits, which undo takes back one by one", async () => {
      const { v } = pair(m, undefined, { posed: true }).his;
      v.setTab("joints");
      v.figure.own.setAngle("spine_02", "flexion", 12);
      await v.setBody("female");
      expect([lean(v), v.figure.own.edited, v.undo()]).toEqual([12, false, false]);
      v.figure.own.setAngle("spine_02", "flexion", 15);
      expect([lean(v), v.undo(), lean(v)]).toEqual([15, true, 12]);
    });

    it("goes on with a drag that is under way", async () => {
      const { v } = pair(m, undefined, { posed: true }).his;
      v.setTab("joints");
      v.beginDrag("elbow_r");
      v.dragTo(0, 0);
      const arm = () => v.figure.own.angles!.upper_arm_r;
      const [his, dragged] = [v.figure, arm()];
      await v.setBody("female");
      expect(arm().flexion).toBeCloseTo(dragged.flexion, 1);
      const handed = arm();
      v.dragTo(0, 0); // on towards the pointer, with her arm
      v.endDrag();
      expect([v.dragging, his.own.angles!.upper_arm_r]).toEqual([false, dragged]);
      expect(arm()).not.toEqual(handed);
    });

    it("leaves its file, the clip being made and the points marked on it, where they are when it comes back", async () => {
      const { v } = pair(m, undefined, { posed: true }).his;
      const marks = [{ structure: "femur_r", point: [0, 1, 0] }] as unknown as Mark[];
      v.figure.motion.openFile(JSON.stringify(FILE), "mine.json");
      v.maker.makeClip();
      v.marks = marks;
      v.selectPose("file/lean");
      await v.setBody("female");
      expect([v.figure.opened, v.maker.making, v.marks, v.figure.pose]).toEqual([null, null, [], null]);
      expect(lean(v)).toBeCloseTo(25, 1); // the file's pose by its angles
      v.selectPose("plank");
      await v.setBody("male");
      expect([v.figure.opened?.name, v.maker.making?.name, v.marks]).toEqual(["mine.json", "my_clip", marks]);
      expect(v.figure.pose).toBe("plank"); // the example, not the file's of that name
    });

    it("finds the one it came from as it was left, where nothing was chosen meanwhile", async () => {
      const { v } = pair(m, undefined, { posed: true }).his;
      const thereAndBack = async () => {
        await v.setBody("female");
        await v.setBody("male");
      };
      v.figure.motion.openFile(JSON.stringify(FILE), "mine.json");
      v.selectPose("file/lean"); // on her by its angles
      await thereAndBack();
      expect([v.figure.pose, v.figure.own.angles]).toEqual(["file/lean", null]);
      await v.selectClip("file/nod");
      v.figure.applyPose("file/nod", 0.5);
      await thereAndBack();
      expect([v.figure.clip, v.figure.time, v.playing]).toEqual(["file/nod", 0.5, true]);
      v.setTab("joints");
      v.figure.putOn("crate"); // of his file: she stands as she starts
      v.figure.own.setAngle("spine_02", "flexion", 12);
      const { angles } = v.figure.own;
      await thereAndBack();
      expect([v.figure.setup, v.figure.own.angles]).toEqual(["crate", angles]);
      await v.setBody("female");
      v.selectPose("plank"); // chosen on her: he takes it
      await v.setBody("male");
      expect([v.figure.setup, v.figure.useFrom?.name]).toEqual([null, "plank"]);
    });

    it("stands as it starts where it has none of the equipment, taken over while Joints is open", async () => {
      const { v } = pair(m, undefined, { posed: true }).his;
      v.figure.motion.openFile(JSON.stringify(FILE), "mine.json");
      v.setTab("joints");
      v.figure.putOn("crate");
      v.figure.own.setAngle("spine_02", "flexion", 12);
      await v.setBody("female");
      expect([v.figure.setup, v.figure.useFrom?.name]).toEqual([null, "stand"]);
      expect(v.figure.own.angles).not.toBeNull();
      expect(Math.abs(lean(v) ?? 0)).toBeLessThan(5);
    });
  });

  it("draws nothing of its own while it comes, its equipment neither", async () => {
    const { load, end } = held();
    const { his, hers } = pair(m, load);
    const bar = new THREE.Group();
    hers.parts.setups.set("pullup_bar", bar);
    const his_bar = new THREE.Group();
    his.v.figure.setups.set("pullup_bar", his_bar);
    his.v.selectPose("chin_up_hang");
    const change = his.v.setBody("female");
    expect([his_bar.visible, bar.parent]).toEqual([true, null]);
    end();
    await change;
    expect([his_bar.parent, bar.parent === null, bar.visible]).toEqual([null, false, true]);
  });
});
