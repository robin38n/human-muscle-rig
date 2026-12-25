import { describe, expect, it } from "vitest";
import { cellOf, meta, stubBrowser, viewer } from "./harness";

stubBrowser();

describe.skipIf(!meta)("undo", () => {
  const m = meta!;

  it("undoes and redoes edits of the own pose, a slider's run of steps as one", () => {
    const { v } = viewer(m);
    v.setTab("joints");
    const start = v.figure.own.angles;
    const elbow = start!.forearm_r?.flexion;
    expect(v.undo()).toBe(false);
    v.figure.own.setAngle("upper_arm_r", "flexion", 10);
    v.figure.own.setAngle("upper_arm_r", "flexion", 20); // the same slider at once: one step
    v.figure.own.setAngle("forearm_r", "flexion", 30);
    expect(v.figure.own.angles!.forearm_r.flexion).toBe(30);
    expect(v.undo()).toBe(true);
    expect([v.figure.own.angles!.upper_arm_r.flexion, v.figure.own.angles!.forearm_r?.flexion]).toEqual([20, elbow]);
    expect(v.undo()).toBe(true);
    expect(v.figure.own.angles).toBe(start);
    expect(v.undo()).toBe(false);
    expect(v.redo()).toBe(true);
    expect(v.figure.own.angles!.upper_arm_r.flexion).toBe(20);
    v.figure.own.setAngle("spine_02", "flexion", 5); // an edit drops what could be redone
    expect(v.redo()).toBe(false);
  });

  it("gives back what hiding, isolating, showing all, clearing and Escape changed, each in one step", () => {
    const { v } = viewer(m);
    const [chest, belly, thigh] = ["pectoralis_major_sternocostal_r", "rectus_abdominis_r", "rectus_femoris_r"].map(
      (id) => cellOf(m, id),
    );
    v.selectPose("plank");
    v.setMode("xray", 0.4);
    v.setHighlight([chest, belly]);
    const stands = () => ({ highlight: [...v.highlight], hidden: [...v.hidden], mode: v.mode });
    const steps: (() => void)[] = [
      () => v.hide([chest]),
      () => v.isolate([thigh]),
      () => v.showAll(),
      () => v.isolate([thigh]),
      () => v.stepBack(), // out of Isolate
      () => v.stepBack(), // nothing highlighted
      () => v.setHighlight([belly]), // a pick is no step
      () => v.clearHighlight(),
    ];
    const seen = [stands()];
    for (const step of steps) {
      step();
      seen.push(stands());
    }
    expect(seen.slice(1)).toEqual([
      { highlight: [belly], hidden: [chest], mode: "xray" },
      { highlight: [thigh], hidden: [chest], mode: "isolate" },
      { highlight: [thigh], hidden: [], mode: "xray" },
      { highlight: [thigh], hidden: [], mode: "isolate" },
      { highlight: [thigh], hidden: [], mode: "xray" },
      { highlight: [], hidden: [], mode: "xray" },
      { highlight: [belly], hidden: [], mode: "xray" },
      { highlight: [], hidden: [], mode: "xray" },
    ]);
    expect(v.stepBack()).toBe(false); // nothing left to go back from, and so no step
    const undone = [7, 5, 4, 3, 2, 1, 0]; // the pick between them goes with the step before it
    for (const at of undone) expect([v.undo(), stands()]).toEqual([true, seen[at]]);
    expect(v.undo()).toBe(false);
    for (const at of [1, 2, 3, 4, 5]) expect([v.redo(), stands()]).toEqual([true, seen[at]]);
    expect([v.figure.pose, v.opacity]).toEqual(["plank", 0.4]);
  });

  it("leaves what was chosen since a step as it is", () => {
    const { v } = viewer(m);
    const thigh = cellOf(m, "rectus_femoris_r");
    v.hide([thigh]);
    v.setMode("xray");
    expect([v.undo(), v.hidden.size, v.mode]).toEqual([true, 0, "xray"]);
    v.redo();
    v.showAll();
    v.setMode("normal");
    expect([v.undo(), v.hidden.size, v.mode]).toEqual([true, 1, "normal"]);
  });
});
