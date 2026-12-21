import { describe, expect, it } from "vitest";
import { meta, stubBrowser, viewer } from "./harness";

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
});
