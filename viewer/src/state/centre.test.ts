import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { DebugState } from "../debug";
import { centreOfMass, segmentsOf } from "../engine/mass";
import type { Model } from "../engine/model";
import { Rig, fromRotations } from "../engine/rig";
import { meta, stubBrowser, viewer } from "./harness";

// The centre of mass the viewer marks (engine/mass.ts): an option of the scene, off at first, drawn by a guide on each
// figure. The harness's figures are bare skeletons, so what is checked is where the guide stands.
stubBrowser();

describe.skipIf(!meta)("the centre of mass in the viewer", () => {
  if (!meta) return;
  const m = meta;
  const rig = new Rig(m);
  const segments = segmentsOf(m, rig);
  // where the pipeline puts it for a pose of the metadata (engine/mass.test.ts holds its numbers)
  const poseCentre = (name: string) => {
    const { rotations, rootTranslation } = m.poses[name];
    return centreOfMass(segments, rig.world(fromRotations(rig, rotations), rootTranslation));
  };
  const guide = (figure: Model) => figure.scene.children.find((c) => c.type === "Group");
  const mark = (figure: Model) => guide(figure)?.getObjectByName("mark")?.position.clone();
  const near = (a: THREE.Vector3 | undefined, b: THREE.Vector3) => expect(a?.distanceTo(b)).toBeLessThan(1e-4);

  it("is off at first, and then the scene holds nothing of it", () => {
    const { v, figures } = viewer(m);
    expect(v.scene.centre).toBe("off");
    v.selectPose("plank");
    v.render();
    for (const f of Object.values(figures)) {
      expect(f.scene.children.length).toBe(m.joints.length); // the bones, and nothing else
      expect(guide(f)).toBeUndefined();
    }
  });

  it("marks the centre of mass of the pose shown, on the floor under a plumb line that reaches over the figure", () => {
    const { v, figures } = viewer(m, "full", new Map([["pullup_bar", new THREE.Group()]])); // the hang's bar
    v.setScene({ centre: "on" });
    for (const name of ["rest", "chin_up_hang", "plank"]) {
      v.selectPose(name);
      v.render();
      const centre = poseCentre(name);
      near(mark(figures.full), centre);
      const line = guide(figures.full)!.getObjectByName("line")!;
      expect([line.position.x, line.position.y, line.position.z]).toEqual([centre.x, 0, centre.z]);
      expect(line.scale.y).toBeGreaterThan(centre.y + 0.2); // over the joints, a plank's too
    }
  });

  it("follows a clip as it is scrubbed, and an own pose as it is changed", () => {
    const { v, figures } = viewer(m);
    v.setScene({ centre: "on" });
    v.selectClip("turn");
    v.scrub(0);
    v.render();
    const start = mark(figures.full)!;
    v.scrub(1.5);
    v.render();
    expect(mark(figures.full)!.distanceTo(start)).toBeGreaterThan(0.01); // the clip bends the spine
    v.scrub(0);
    v.render();
    near(mark(figures.full), start);
    v.selectPose("rest");
    v.figure.own.start({ upper_arm_r: { flexion: 90 }, upper_arm_l: { flexion: 90 } }, v.figure.own.rootTranslation, {
      place: true,
    }); // arms forward: the weight goes forward
    v.render();
    const forward = mark(figures.full)!;
    expect(forward.z).toBeGreaterThan(poseCentre("rest").z + 0.005);
  });

  it("stands on each figure of the comparison, in the same place", () => {
    const { v, figures } = viewer(m);
    v.setScene({ centre: "on" });
    v.setCompare(true);
    v.selectPose("plank");
    v.render();
    near(mark(figures.full), poseCentre("plank"));
    near(mark(figures.lite), poseCentre("plank"));
    v.setCompare(false);
    v.setVariant("lite"); // drawn with the figure it is on
    v.render();
    expect(figures.lite.scene.visible && !figures.full.scene.visible).toBe(true);
    near(mark(figures.lite), poseCentre("plank"));
  });

  it("is taken off the scene again with the option", () => {
    const { v, figures } = viewer(m);
    v.setScene({ centre: "on" });
    expect(Object.values(figures).every((f) => f.scene.children.length === m.joints.length + 1)).toBe(true);
    v.setScene({ centre: "off" });
    expect(Object.values(figures).every((f) => f.scene.children.length === m.joints.length)).toBe(true);
    v.render(); // and nothing is placed
  });

  it("takes the colours of the theme", () => {
    const { v, figures } = viewer(m);
    v.setScene({ centre: "on" });
    const ink = () =>
      (
        guide(figures.full)!.getObjectByName("line") as THREE.Mesh & { material: { color: THREE.Color } }
      ).material.color.getHex();
    v.setTheme("light");
    const light = ink();
    v.setTheme("dark");
    expect(ink()).not.toBe(light);
  });

  it("is in the state, which rebuilds it; a state copied before it reads as off", () => {
    const { v } = viewer(m);
    v.setScene({ centre: "on" });
    const state = JSON.parse(JSON.stringify(v.state())) as DebugState;
    expect(state.scene?.centre).toBe("on");

    const other = viewer(m);
    other.v.setState(state);
    expect(other.v.scene.centre).toBe("on");
    expect(guide(other.figures.full)).toBeDefined();

    const { centre, ...before } = state.scene!;
    expect(centre).toBe("on");
    other.v.setState({ ...state, scene: before as DebugState["scene"] });
    expect(other.v.scene.centre).toBe("off"); // the reference picture has none
    expect(guide(other.figures.full)).toBeUndefined();
    other.v.setState({ ...state, scene: undefined, theme: undefined, about: undefined } as never);
    expect(other.v.scene.centre).toBe("off"); // a few parts of a state leave it alone
  });

  it("is remembered, and not drawn in the reference picture of the bare page", () => {
    const stored = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => void stored.set(key, value),
    });
    const first = viewer(m);
    first.v.setScene({ centre: "on" });
    expect(stored.get("hmr.centre")).toBe("on");
    first.v.setUiVisible(false);
    expect(first.v.scene.centre).toBe("off");
    expect(guide(first.figures.full)).toBeUndefined();
    first.v.setUiVisible(true);
    expect(first.v.scene.centre).toBe("on");
    expect(viewer(m).v.scene.centre).toBe("on"); // the next visit
  });
});
