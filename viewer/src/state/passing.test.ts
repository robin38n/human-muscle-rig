import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { Vec3 } from "../engine/meta";
import { currentPose } from "../engine/model";
import { seen, spanFor } from "../engine/sight";
import { FEMALE, MALE, bone, examples, figureParts, meta, running, stubBrowser, surfaces, viewer } from "./harness";

// What is chosen while the viewer draws its frames: the figure goes there from where it is, and the view with it
// (Viewer.#go, Figure.pass). The way itself is engine/passage.test.ts's.
stubBrowser();

describe.skipIf(!meta)("a pose or clip chosen while frames are drawn", () => {
  const m = meta!;
  const setups = () => new Map(Object.keys(m.setups).map((name) => [name, new THREE.Group()]));
  const made = (still = false) => {
    const w = viewer(m, "full", setups());
    return { ...w, frame: running(w, still) };
  };
  const far = (a: THREE.Quaternion, [x, y, z, w] = [0, 0, 0, 1]) => a.angleTo(new THREE.Quaternion(x, y, z, w));

  it("is the figure's at once, and drawn on the way there", () => {
    const { v, figures, frame } = made();
    const thigh = () => bone(figures.full, "thigh_r").clone();
    const { rotations } = m.poses.squat_bottom;
    const stood = thigh();
    v.selectPose("squat_bottom");
    frame();
    expect(v.figure.pose).toBe("squat_bottom");
    expect(v.state().angles.thigh_r.flexion).toBeGreaterThan(60); // what reads the pose has the one chosen
    expect(v.figure.currentPose().rotations.thigh_r).toEqual(rotations.thigh_r.map((x) => expect.closeTo(x, 9)));
    expect(thigh().angleTo(stood)).toBeLessThan(0.1); // the picture is on its way
    frame(20, 10);
    expect(far(thigh(), rotations.thigh_r)).toBeGreaterThan(0.1);
    expect(thigh().angleTo(stood)).toBeGreaterThan(0.1);
    frame(20, 60);
    expect([v.figure.arrived, v.figure.passing]).toEqual([1, 0]);
    expect(far(thigh(), rotations.thigh_r)).toBeLessThan(1e-6);
  });

  it.skipIf(!meta?.cover)("gives the skin of raised arms its morphs on the way as in the pose", () => {
    const { v, figures, frame } = made();
    const { skin } = figures.full.layers;
    const { morphs } = m.cover!;
    const taken = morphs.map(() => 0);
    Object.assign(skin, { morphs });
    Object.assign(skin.mesh, { morphTargetInfluences: taken });
    const axis = (joint: string, k: number) =>
      new THREE.Vector3().setComponent(k, 1).applyQuaternion(bone(figures.full, joint)); // these bones have no parents
    const asked = () =>
      morphs.map(({ joint, against, row, column }) =>
        expect.closeTo(axis(against, row).dot(axis(joint, column)) - (row === column ? 1 : 0), 6),
      );
    const most = () => Math.max(...taken.map(Math.abs));
    v.selectPose("arms_overhead");
    frame(20, 10);
    expect([v.figure.arrived < 1, taken]).toEqual([true, asked()]);
    const halfway = most();
    frame(20, 80);
    expect([v.figure.arrived, taken]).toEqual([1, asked()]);
    expect(halfway).toBeGreaterThan(0.01);
    expect(most()).toBeGreaterThan(2 * halfway);
  });

  it("is there at once for someone who asks for less motion, and for a tool", async () => {
    const { v, figures, frame } = made(true);
    v.selectPose("squat_bottom");
    expect(v.figure.arrived).toBe(1);
    frame();
    expect(far(bone(figures.full, "thigh_r"), m.poses.squat_bottom.rotations.thigh_r)).toBeLessThan(1e-6);
    const { v: moving, frame: on } = made();
    await moving.setPose({ pose: "plank" });
    expect(moving.figure.arrived).toBe(1);
    on();
    expect(moving.figure.arrived).toBe(1);
  });

  it("may change on the way: no jump, and there in the end", () => {
    const { v, figures, frame } = made();
    const at = () => v.figure.world(true).position.map((p) => p.clone());
    let last = at();
    const step = (most: number) => {
      frame(16);
      const now = at();
      expect(Math.max(...now.map((p, j) => p.distanceTo(last[j])))).toBeLessThan(most);
      last = now;
    };
    for (const pose of ["handstand", "plank", "side_split", "stand"]) {
      v.selectPose(pose);
      for (let i = 0; i < 12; i++) step(0.16); // metres a joint goes in a frame, the fastest of all
    }
    for (let i = 0; i < 60; i++) step(0.16);
    expect(far(bone(figures.full, "thigh_r"), m.poses.stand.rotations.thigh_r)).toBeLessThan(1e-6);
  });

  it("starts a clip as the figure gets to it, and goes back to run round one that ends elsewhere", () => {
    const { v, frame } = made();
    v.selectPose("handstand");
    frame(20, 60);
    void v.selectClip("turn"); // two seconds of a back that bends, and stays bent
    frame(20, 10);
    expect([v.playing, v.figure.time]).toEqual([true, 0]);
    while (v.figure.arrived < 1) frame();
    expect(v.figure.time).toBeLessThan(0.3);
    v.loop = true;
    while (v.figure.time < 1.9) frame();
    frame(20, 8);
    expect(v.figure.arrived).toBeLessThan(1); // on its way back
    expect(v.figure.time).toBeLessThan(0.05);
    frame(20, 40);
    expect(v.figure.time).toBeGreaterThan(0.1);
    v.loop = false;
    while (v.playing) frame();
    expect(v.figure.time).toBe(2);
    v.togglePlay(); // from the start again
    expect([v.figure.time, v.figure.arrived]).toEqual([0, 0]);
    v.scrub(1.5); // taken by hand: there at once
    expect([v.figure.time, v.figure.arrived]).toEqual([1.5, 1]);
  });

  it("keeps the whole figure in the picture on the way there", () => {
    const { v, view, frame } = made();
    for (const pose of ["handstand", "supine_rest", "plank", "human_flag", "side_split", "chin_up_hang"]) {
      v.selectPose(pose);
      while (v.figure.arrived < 1 || view.shown !== view.sight) {
        frame(16);
        const at = view.project(v.figure.skinDrawn());
        for (const [x, y] of at) {
          expect(Math.min(x, 800 - x), pose).toBeGreaterThan(-8);
          expect(Math.min(y, 600 - y), pose).toBeGreaterThan(-8);
        }
      }
      expect(spanFor(v.figure.extent(), view.sight, view.lens())).toBeLessThan(view.sight.span);
    }
  });

  it("goes along with a place looked at closely, and in a clip where that moves far", () => {
    const { v, view, frame } = made();
    const head = v.figure.rig.index.get("head")!;
    const place = () => v.figure.world(true).position[head];
    const off = () => {
      const [at] = seen([place()], view.shown, view.lens());
      return Math.hypot(at![0], at![1]);
    };
    const at = place();
    v.setState({ camera: { type: "perspective", position: [at.x, at.y, at.z + 0.8], target: at.toArray(), fov: 35 } });
    v.navigate({ kind: "zoom", factor: 1.01 }, false);
    v.selectPose("supine_rest");
    while (v.figure.arrived < 1) {
      frame();
      expect(off()).toBeLessThan(0.1);
    }
    v.selectPose("stand");
    frame(20, 60);
    void v.selectClip("turn"); // the head goes down by a third of a metre
    let most = 0;
    for (let i = 0; i < 130; i++) {
      frame();
      most = Math.max(most, off());
    }
    expect(most).toBeGreaterThan(0.2); // it may move about in the picture
    expect(most).toBeLessThan(0.75); // and stays in it
  });

  it("ends with a picture of the figure where it stands, also after a frame that took long", () => {
    const { v, view, frame, touched } = made();
    v.selectPose("stand");
    frame(20, 100);
    v.selectPose("side_bend_left"); // so like it that the view stays
    frame(20, 5);
    const pictures = touched.drawn.length;
    frame(3000); // the page was in the background meanwhile
    expect([v.figure.arrived, touched.drawn.length]).toEqual([1, pictures + 1]);
    v.selectPose("stand");
    frame();
    v.figure.arrive(); // whatever ends the way, and whether the view moves by it or not
    expect(view.state.dirty).toBe(true);
  });

  // the figure in the middle of the picture, close to a joint of it
  const closeTo = (name: string) => {
    const w = made();
    const joint = w.v.figure.rig.index.get(name)!;
    const at = w.v.figure.world().position[joint];
    const [position, target] = [[at.x, at.y, at.z + 0.8] as Vec3, at.toArray()];
    w.v.setState({ camera: { type: "perspective", position, target, fov: 35 } });
    w.v.navigate({ kind: "zoom", factor: 1.01 }, false);
    /** How far from the middle the joint is, as the figure stands. */
    const off = () => {
      const [place] = seen([w.v.figure.world().position[joint]], w.view.shown, w.view.lens());
      return Math.hypot(place![0], place![1]);
    };
    return { ...w, joint, off };
  };

  it("has the view go along to the end, also over a frame that took long", () => {
    const { v, frame, off } = closeTo("head");
    v.selectPose("squat_bottom");
    frame(20, 5);
    frame(3000);
    expect([v.figure.arrived, off() < 0.1]).toEqual([1, true]);
  });

  it("comes close to a structure where the figure takes it, though it is still on its way", () => {
    const { v, view, click, frame } = made();
    const joint = v.figure.rig.index.get("spine_03")!;
    const belly = () => v.figure.world().position[joint];
    vi.spyOn(v.figure, "cornersOf").mockImplementation((cells) =>
      cells.size ? [-0.1, 0.1].map((x) => belly().clone().addScalar(x)) : [],
    );
    v.selectPose("squat_bottom");
    frame(20, 8);
    click(m.structures[0].cell, 0, true);
    let last = view.shown.target.clone();
    for (let i = 0; i < 100; i++) {
      frame();
      expect(view.shown.target.distanceTo(last)).toBeLessThan(0.12); // it glides there
      last = view.shown.target.clone();
    }
    const [at] = seen([belly()], view.shown, view.lens());
    expect(Math.hypot(at![0], at![1])).toBeLessThan(0.05);
    expect(view.shown.span).toBeLessThan(0.6);
  });

  it("has the view glide to a clip that begins in the pose shown, though the figure has no way to go", () => {
    const rest = { ...m.poses.rest, rootTranslation: [0, 0, 0] as Vec3 }; // as the clip begins
    const w = viewer({ ...m, poses: { ...m.poses, rest } }, "full", setups(), { size: [300, 700] });
    const { v, view } = w;
    const frame = running(w);
    v.selectPose("rest");
    v.navigate({ kind: "preset", preset: "left" });
    frame(20, 100);
    const { shown } = view;
    void v.selectClip("turn"); // it bends forwards, which takes more room from the side
    expect([v.figure.arrived, view.shown.span]).toEqual([1, shown.span]);
    expect(view.sight.span === shown.span && view.sight.target.equals(shown.target)).toBe(false);
    let last = view.shown;
    for (let i = 0; i < 60; i++) {
      frame();
      expect(Math.abs(Math.log(view.shown.span / last.span)) + view.shown.target.distanceTo(last.target)).toBeLessThan(
        0.1,
      );
      last = view.shown;
    }
    expect(last).toBe(view.sight);
  });

  it("does not stop a clip that plays for an undo that moves nothing", () => {
    const { v, frame } = made();
    void v.selectClip("turn");
    while (v.figure.arrived < 1) frame();
    frame(20, 10);
    v.hide([m.structures[0].cell]);
    const { time } = v.figure;
    v.undo();
    v.undo(); // there is nothing left to undo
    expect(v.figure.arrived).toBe(1);
    frame(20, 5);
    expect(v.figure.time - time).toBeCloseTo(0.1);
  });

  it("sets an own pose down as it stands, not as it is drawn on its way", () => {
    // the lowest point goes with the root here, as there is no skin
    const root = (soon: boolean) => {
      const { v, figures, frame } = made();
      const { root: low } = figures.full;
      for (const { mesh } of Object.values(figures.full.layers)) {
        mesh.getVertexPosition = (_, to) => low.getWorldPosition(to);
      }
      v.selectPose("chin_up_hang");
      frame(20, soon ? 3 : 100);
      v.setTab("joints");
      frame(20, soon ? 3 : 100);
      v.leap(() => v.figure.own.letGo());
      frame(20, 100);
      return v.figure.own.rootTranslation[1];
    };
    expect(root(true)).toBeCloseTo(root(false), 6);
  });

  it("goes back until an own pose is whole again that was bent out of the picture", () => {
    const { v, frame, whole } = made();
    v.navigate({ kind: "frame" }, false);
    v.setTab("joints");
    frame();
    for (const arm of ["upper_arm_l", "upper_arm_r"]) v.figure.own.setAngle(arm, "abduction", 170);
    expect(whole()).toBe(false);
    frame(20, 60);
    expect(whole()).toBe(true);
  });

  it("has the equipment of the start go before that of the goal comes", () => {
    const w = made();
    const { v, frame } = w;
    const seenOf = () => [...v.figure.setups].filter(([, group]) => group.visible).map(([name]) => name);
    const steel = () => v.figure.materials.of("steel").opacity;
    v.selectPose("chin_up_hang");
    frame();
    expect(seenOf()).toEqual([]);
    frame(20, 60);
    expect([seenOf(), steel()]).toEqual([["pullup_bar"], 1]);
    v.selectPose("human_flag");
    expect(v.figure.setup).toBe("pole");
    frame();
    expect(seenOf()).toEqual(["pullup_bar"]);
    let least = 1;
    while (v.figure.arrived < 1) {
      frame();
      least = Math.min(least, steel());
    }
    expect(least).toBeLessThan(0.1); // gone between the two
    expect([seenOf(), steel()]).toEqual([["pole"], 1]);
  });

  it("is taken over to edit as it was chosen, and undone the same way", () => {
    const { v, frame } = made();
    v.selectPose("squat_bottom");
    frame(20, 5);
    v.setTab("joints");
    const { flexion } = v.figure.own.angles!.shin_r;
    expect(flexion).toBeGreaterThan(80);
    v.figure.own.setAngle("forearm_r", "flexion", 70);
    frame(20, 60);
    v.undo();
    expect(v.figure.own.angles!.forearm_r?.flexion ?? 0).toBeLessThan(60);
    expect(v.figure.arrived).toBe(0); // seen going back
    frame(20, 40);
    expect(v.figure.arrived).toBe(1);
  });

  it.skipIf(!examples || !surfaces)("goes there on both bodies side by side, together", async () => {
    const hers = figureParts(m, "full", setups(), { body: FEMALE });
    const w = viewer(m, "full", setups(), { body: MALE, bodies: [MALE, FEMALE], openOther: async () => hers.parts });
    const frame = running(w);
    const { v } = w;
    await v.setCompareBodies(true);
    v.selectPose("handstand");
    frame();
    await v.other!.shown;
    frame(20, 10);
    const [his, her] = [w.figures.full, hers.figures.full].map((f) => bone(f, "root"));
    const [stand, over] = ["stand", "handstand"].map((pose) => m.poses[pose].rotations.root);
    expect(Math.min(far(her, stand), far(her, over))).toBeGreaterThan(0.1); // on the way
    expect(his.angleTo(her)).toBeLessThan(0.3);
    frame(20, 60);
    expect(currentPose(hers.figures.full).rootTranslation[1]).toBeCloseTo(m.poses.handstand.rootTranslation[1], 6);
  });
});
