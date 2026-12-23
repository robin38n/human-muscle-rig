import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Body } from "../bodies";
import type { DebugState } from "../debug";
import type { Meta, Pose, PropSpec } from "../engine/meta";
import { Mirror } from "../engine/mirror";
import { currentPose } from "../engine/model";
import { examples, figureParts, meta, rebuilt, stubBrowser, surfaces, viewer } from "./harness";

// The other side of what is shown (Viewer.setOtherSide): its mirror image in everything that reads the shown pose. The
// image itself is engine/mirror.test.ts's.
stubBrowser();

const MALE: Body = { id: "male", metadata: "human-muscle-rig.json" };
const FEMALE: Body = { id: "female", metadata: "human-muscle-rig.female.json" };
const across = (p: THREE.Vector3) => new THREE.Vector3(-p.x, p.y, p.z);

describe.skipIf(!meta)("the other side", () => {
  if (!meta) return;
  const m = meta;
  const mirror = new Mirror(m);
  // a pose to compare with, to rounding
  const near = ({ rotations, rootTranslation }: Pose) => ({
    rotations: Object.fromEntries(Object.entries(rotations).map(([j, q]) => [j, q.map((v) => expect.closeTo(v, 9))])),
    rootTranslation: rootTranslation.map((v) => expect.closeTo(v, 9)),
  });
  const cells = new Map(m.structures.map((s) => [s.cell, m.structures.find((t) => t.id === s.mirror)?.cell ?? s.cell]));

  it("is the mirror image of the pose shown, on each model, from one pose to the next until it is switched off", () => {
    const { v, figures } = viewer(m, "full", new Map([["pole", new THREE.Group()]])); // the flag's
    v.selectPose("deep_lunge");
    const lunge = currentPose(figures.full);
    v.setOtherSide(true);
    expect(currentPose(figures.full)).toEqual(near(mirror.pose(lunge)));
    v.setCompare(true);
    expect(currentPose(figures.lite)).toEqual(near(mirror.pose(lunge)));
    v.selectPose("human_flag");
    const flag = currentPose(figures.full);
    v.setOtherSide(false);
    for (const figure of [figures.full, figures.lite]) expect(currentPose(figure)).toEqual(near(mirror.pose(flag)));
    v.selectPose("deep_lunge");
    expect(currentPose(figures.full)).toEqual(near(lunge));
  });

  it("is what reads the shown pose reads: angles, stretch, muscles in use, centre of mass", () => {
    const { v, figures } = viewer(m);
    v.setScene({ centre: "on" });
    v.setStretchShown(true);
    v.selectPose("deep_lunge");
    const read = () => {
      v.render();
      const mark = figures.full.scene.getObjectByName("mark")!.position.clone();
      return { angles: v.state().angles, stretched: v.figure.stretched, use: v.figure.use!, mark };
    };
    const was = read();
    v.setOtherSide(true);
    const is = read();
    expect(was.angles.thigh_r.flexion).not.toBeCloseTo(was.angles.thigh_l.flexion, 0);
    expect(is.angles.thigh_l.flexion).toBeCloseTo(was.angles.thigh_r.flexion, 1);
    expect(is.angles.thigh_r.flexion).toBeCloseTo(was.angles.thigh_l.flexion, 1);
    expect([...is.stretched.keys()].sort()).toEqual([...was.stretched.keys()].map((c) => cells.get(c)).sort());
    expect(is.use.drives!.gluteus_maximus_l).toBe(was.use.drives!.gluteus_maximus_r);
    expect(is.use.drives!.gluteus_maximus_r).toBe(was.use.drives!.gluteus_maximus_l);
    expect(is.mark.distanceTo(across(was.mark))).toBeLessThan(1e-9);
  });

  it("turns the equipment over with what a hand or foot holds of it", () => {
    // a setup's nodes, a block at each prop's place or for each part of a ring or a band, and a post on one side
    const block = (name: string) => Object.assign(new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.1, 0.1)), { name });
    const post: PropSpec = { id: "post", kind: "box", at: [0.6, 1, 0], size: [0.1, 2, 0.1] };
    const nodes = (props: PropSpec[]) =>
      new THREE.Group().add(
        ...props.map(({ id, kind, at }) => {
          const parts = { ring: ["ring", "strap"], band: ["band"], box: [], cylinder: [] }[kind];
          const node = parts.length ? new THREE.Group().add(...parts.map(block)) : block(id);
          node.position.fromArray(at);
          return Object.assign(node, { name: id });
        }),
      );
    const band: PropSpec = {
      id: "band",
      kind: "band",
      at: [-0.08, 2.29, 0.01],
      anchor: "instep_r",
      length: 1,
      longest: 2.5,
      radius: 0.006,
    };
    const banded = [...m.setups.pullup_bar.props!, band];
    const own: Meta = { ...m, setups: { ...m.setups, banded_bar: { ...m.setups.pullup_bar, props: banded } } };
    const setups = new Map(["rings", "banded_bar"].map((name) => [name, nodes([...own.setups[name].props!, post])]));
    const { v } = viewer(own, "full", setups);
    for (const [pose, setup, parts] of [
      ["ring_support", "rings", ["ring_r/ring", "ring_l/strap", "post"]],
      ["deep_lunge", "banded_bar", ["band/band", "bar", "post"]], // the band to a foot that is not where its twin is
    ] as const) {
      v.selectPose(pose);
      v.figure.showSetup(setup);
      const placed = () => {
        v.render();
        const group = setups.get(setup)!;
        group.updateMatrixWorld(true);
        return parts.map((path) => {
          const node = path.split("/").reduce<THREE.Object3D>((o, id) => o.children.find((c) => c.name === id)!, group);
          return node.localToWorld(new THREE.Vector3(0, 0.3, 0));
        });
      };
      const was = placed();
      v.setOtherSide(true);
      placed().forEach((p, i) => expect(p.distanceTo(across(was[i])), parts[i]).toBeLessThan(1e-9));
      v.setOtherSide(false);
      placed().forEach((p, i) => expect(p.distanceTo(was[i]), parts[i]).toBeLessThan(1e-9));
    }
  });

  it("takes the camera across, so that the picture is its mirror image, and back to where it was", () => {
    const { v } = viewer(m);
    const at = () => v.state().camera.position;
    const near = (place: number[]) => place.map((x) => expect.closeTo(x, 9));
    v.setState({ camera: { type: "perspective", position: [2, 1.2, 0.5], target: [0.1, 1, 0], fov: 35 } });
    v.setOtherSide(true);
    expect([at(), v.state().camera.target]).toEqual([near([-2, 1.2, 0.5]), near([-0.1, 1, 0])]);
    v.setOtherSide(false);
    expect(at()).toEqual(near([2, 1.2, 0.5]));
  });

  it("starts from its own front side", () => {
    const { v, view, whole } = viewer(m);
    const { azimuth } = view.sight;
    v.setOtherSide(true);
    v.selectPose("plank"); // long from front to back: seen from farther round, the same way round
    expect(view.sight.azimuth).toBeLessThan(-azimuth);
    v.selectPose("stand");
    expect(view.sight.azimuth).toBeCloseTo(-azimuth);
    v.navigate({ kind: "orbit", left: 1, up: 0 });
    v.resetView();
    expect([view.sight.azimuth, whole()]).toEqual([expect.closeTo(-azimuth), true]);
  });

  const FILE = {
    poses: { lean: { angles: { spine_02: { side_bend: 8 }, upper_arm_r: { flexion: 60 } } } },
    clips: { sway: { keys: ["stand", "lean"].map((pose, time) => ({ time, pose })) } },
  };
  const placed = { motion: examples!, surface: (name: string) => surfaces![name] };

  describe.skipIf(!examples || !surfaces)("of a file's poses and clips", () => {
    async function swaying() {
      const made = viewer(m, "full", undefined, placed);
      made.v.figure.motion.openFile(JSON.stringify(FILE), "mine.json");
      await made.v.selectClip("file/sway");
      made.v.figure.applyPose("file/sway", 0.75);
      return made;
    }

    it("plays on in a running clip, at the same time", async () => {
      const { v, figures } = await swaying();
      const was = currentPose(figures.full);
      v.setOtherSide(true);
      expect([v.playing, v.figure.clip, v.figure.time]).toEqual([true, "file/sway", 0.75]);
      v.figure.extent(); // the whole clip looked through for the room it takes: the frame shown stays
      expect(currentPose(figures.full)).toEqual(near(mirror.pose(was)));
      v.figure.applyPose("file/sway", 0.5); // another frame
      const next = currentPose(figures.full);
      v.setOtherSide(false);
      expect(currentPose(figures.full)).toEqual(near(mirror.pose(next)));
    });

    it("ends where a pose or clip is taken over to edit, which takes it as it is written", async () => {
      const { v } = await swaying();
      v.setOtherSide(true);
      v.maker.makeClip("file/sway"); // its keys are the written ones
      expect([v.otherSide, v.figure.clip]).toEqual([false, "making/sway"]);
      v.setOtherSide(true);
      v.selectPose("file/lean");
      v.setTab("joints");
      expect(v.otherSide).toBe(false);
      expect(v.figure.own.angles!.upper_arm_r.flexion).toBeCloseTo(60, 1);
      v.setOtherSide(true); // the handles and the sliders are those of the side written
      expect(v.otherSide).toBe(false);
      v.setTab("poses");
      v.setOtherSide(true); // to look at: the own pose stays as written
      expect(v.otherSide).toBe(true);
      expect(v.state().angles.upper_arm_r.flexion).toBeCloseTo(60, 1);
      expect(v.figure.currentAngles().upper_arm_l.flexion).toBeCloseTo(60, 1);
      v.setTab("joints"); // the own pose is edited on
      expect(v.otherSide).toBe(false);
      v.setTab("moves");
      v.selectPose("file/lean");
      v.setOtherSide(true);
      v.maker.addKey(2); // the pose shown, taken over as a key
      expect([v.otherSide, v.figure.own.angles!.upper_arm_r.flexion]).toEqual([false, expect.closeTo(60, 1)]);
    });
  });

  it("is in the state, which rebuilds it; a state copied before it shows the side written", () => {
    const first = viewer(m).v;
    first.selectPose("side_bend_left");
    first.setOtherSide(true);
    const state = JSON.parse(first.stateText()) as DebugState;
    expect(state.otherSide).toBe(true);
    const { v, figures } = viewer(m);
    void v.setState(state);
    expect([v.otherSide, JSON.parse(v.stateText())]).toEqual([true, rebuilt(state)]);
    void v.setState({ highlight: [] }); // a part of a state leaves it alone
    expect(v.otherSide).toBe(true);
    const { otherSide, ...before } = state;
    void v.setState(before);
    expect([otherSide, v.otherSide]).toEqual([true, false]);
    expect(currentPose(figures.full).rotations).toMatchObject(near(m.poses.side_bend_left).rotations);
  });

  it("is that of both bodies in the comparison of the sexes", async () => {
    const hers = figureParts(m, "full", undefined, { body: FEMALE });
    const { v, figures } = viewer(m, "full", undefined, {
      body: MALE,
      bodies: [MALE, FEMALE],
      openOther: async () => hers.parts,
    });
    v.selectPose("deep_lunge");
    await v.setCompareBodies(true);
    const was = currentPose(hers.figures.full);
    v.setOtherSide(true);
    for (const { full } of [figures, hers.figures]) expect(currentPose(full)).toEqual(near(mirror.pose(was)));
    v.selectPose("side_bend_left");
    v.render(); // the other body follows each frame drawn
    await v.other!.shown;
    expect(currentPose(hers.figures.full)).toEqual(near(currentPose(figures.full)));
  });
});
