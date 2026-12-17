import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { DebugState } from "./debug";
import type { Variant } from "./engine/meta";
import type { Model } from "./engine/model";
import { FPS } from "./engine/keys";
import { ROLE_COLORS, roleColor } from "./engine/roles";
import type { Viewer } from "./state.svelte";
import { cellOf, colour, examples, meta, stubBrowser, surfaces, viewer } from "./state/harness";

// The Viewer: the models, their display and the comparison, the own pose's holds, and what the panel asks of it. The
// parts in state/ have their tests beside them.
stubBrowser();

describe.skipIf(!meta)("the full and the lighter model", () => {
  const m = meta!;

  it("starts on the full model, with every mode; the lighter model has the solid view only", () => {
    const { v } = viewer(m);
    expect(v.variant).toBe("full");
    expect(v.hasLite).toBe(true);
    expect(v.modes).toEqual(["normal", "xray", "isolate"]);
    v.setVariant("lite");
    expect(v.modes).toEqual(m.variants!.lite!.modes);
    expect(v.file).toBe("lite.glb");
  });

  it("shows one model at a time", () => {
    const { v, figures } = viewer(m);
    const shown = () => [figures.full.scene.visible, figures.lite.scene.visible];
    expect(shown()).toEqual([true, false]);
    v.setVariant("lite");
    expect([v.variant, ...shown()]).toEqual(["lite", false, true]);
    v.setVariant("full");
    expect([v.variant, ...shown()]).toEqual(["full", true, false]);
    expect(() => v.setVariant("medium" as Variant)).toThrow(/no medium model/);
  });

  it("falls back to solid on the way to the lighter model and refuses the other modes there", () => {
    const { v } = viewer(m);
    v.setMode("xray", 0.5);
    v.setHighlight([cellOf(m, "iliacus_r")]);
    v.setVariant("lite");
    expect(v.mode).toBe("normal");
    expect([...v.highlight]).toEqual([cellOf(m, "iliacus_r")]); // the highlight goes with it
    expect(() => v.setMode("xray")).toThrow(/lite model has no xray/);
    expect(() => v.setMode("isolate")).toThrow(/lite model has no isolate/);
    v.setMode("normal");
    v.setVariant("full");
    v.setMode("isolate"); // back on the full model
    expect(v.mode).toBe("isolate");
  });

  it("puts the other model in the pose and at the time of the clip shown", () => {
    const { v, figures } = viewer(m);
    const bone = (figure: Model) => figure.boneByName.get("spine_01")!.quaternion;
    v.setPose({ clip: "turn", time: 1 });
    const turned = bone(figures.full).clone();
    expect(turned.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.1); // the clip does turn the bone
    expect(bone(figures.lite).angleTo(new THREE.Quaternion())).toBe(0); // the other figure has not moved yet
    v.setVariant("lite");
    expect([v.clip, v.time]).toEqual(["turn", 1]);
    expect(bone(figures.lite).angleTo(turned)).toBeLessThan(1e-3); // the same turn, to rounding
  });

  it("keeps an own pose when the model changes", () => {
    const { v } = viewer(m);
    v.setAngles({ upper_arm_r: { flexion: 40 } }, [0, 0.1, 0]);
    v.setVariant("lite");
    expect(v.state().angles).toEqual({ upper_arm_r: { flexion: 40 } });
    expect(v.rootTranslation).toEqual([0, 0.1, 0]);
  });

  it("keeps the layers on the full model while the lighter one is shown", () => {
    const { v } = viewer(m);
    v.setVariant("lite");
    v.setLayers({ bones: false });
    expect(v.layers.bones).toBe(false);
    expect(v.state().layers.bones).toBe(false);
    v.setVariant("full");
    expect(v.state().layers.bones).toBe(false);
  });

  describe("patches", () => {
    if (!meta) return;
    const patch = m.patches!.find((p) => p.deep.length > 0)!;
    const [cover, deep] = [cellOf(m, patch.covering), cellOf(m, patch.deep[0])];

    it("is highlighted with the deep structure, in both models", () => {
      for (const start of ["full", "lite"] as const) {
        const { v, palette } = viewer(m, start);
        expect(colour(m, palette, patch.cell)).toEqual(colour(m, palette, cover)); // the covering's own paint
        v.setHighlight([deep]);
        expect(colour(m, palette, patch.cell)).toEqual([214, 48, 38]);
      }
    });

    it("takes the strongest role among the structures it stands for", () => {
      const { v, palette } = viewer(m);
      v.setRoles({ drives: [patch.deep[0]], holds: patch.deep.slice(1) }); // the covering structure has none
      expect(colour(m, palette, patch.cell)).toEqual(ROLE_COLORS.drives);
    });

    it("copies its covering cell on the veil of the x-ray view, so that nothing bleeds into it", () => {
      const { v, palette, veilPalette } = viewer(m);
      v.setMode("xray", 0.3);
      v.setHighlight([deep]);
      expect(colour(m, veilPalette, patch.cell)).toEqual(colour(m, veilPalette, cover));
      expect(colour(m, palette, patch.cell)).toEqual(colour(m, palette, cover)); // cut out with it
    });

    it("is selected by a click as the covering structure, and cleared as the highlighted ones", () => {
      const { v, click } = viewer(m);
      click(patch.cell);
      expect([...v.highlight]).toEqual([cover]);
      click(patch.cell);
      expect([...v.highlight]).toEqual([]);
      v.setHighlight([deep]);
      click(patch.cell); // the red spot: its deep structure goes
      expect([...v.highlight]).toEqual([]);
      click(null);
      expect([...v.highlight]).toEqual([]);
    });
  });
});

describe.skipIf(!meta)("muscles in use and stretched, with their intensity", () => {
  if (!meta) return;
  const m = meta;
  const [abs, erector] = [cellOf(m, "rectus_abdominis_r"), cellOf(m, "erector_spinae_r")];
  const plank = m.poses.plank.use!;

  it("paints the muscles the pose uses at their intensity while In use is on", () => {
    const { v, palette } = viewer(m);
    v.selectPose("plank");
    const plain = colour(m, palette, abs);
    v.setUseShown(true);
    expect(colour(m, palette, abs)).toEqual(roleColor("drives", plank.drives!.rectus_abdominis_r));
    expect(colour(m, palette, erector)).toEqual(roleColor("holds", plank.holds!.erector_spinae_r));
    v.selectPose("front_split"); // no data: nothing in use
    expect(v.use).toBeNull();
    expect(colour(m, palette, abs)).toEqual(plain);
    v.selectPose("plank");
    v.setUseShown(false);
    expect(colour(m, palette, abs)).toEqual(plain);
  });

  it("keeps the data of the pose an own pose was taken over from, and records it", () => {
    const { v, palette } = viewer(m);
    v.selectPose("plank");
    v.setUseShown(true);
    v.setTab("joints"); // an own pose now
    expect(v.pose).toBeNull();
    expect(v.useFrom).toEqual({ kind: "pose", name: "plank" });
    expect(colour(m, palette, abs)).toEqual(roleColor("drives", plank.drives!.rectus_abdominis_r));
    const state = v.state();
    expect(state.use).toBe(true);
    expect(state.useFrom).toEqual({ kind: "pose", name: "plank" });

    const other = viewer(m);
    other.v.setState(JSON.parse(JSON.stringify(state)) as DebugState);
    expect(other.v.useFrom).toEqual({ kind: "pose", name: "plank" });
    expect(colour(m, other.palette, abs)).toEqual(roleColor("drives", plank.drives!.rectus_abdominis_r));
  });

  it("takes roles from the app as lists or with intensities, the muscles in use beside them", () => {
    const { v, palette } = viewer(m);
    v.setRoles({ holds: { rectus_abdominis_r: 0.5 } });
    expect(colour(m, palette, abs)).toEqual(roleColor("holds", 0.5));
    v.setRoles({ holds: ["rectus_abdominis_r"] });
    expect(colour(m, palette, abs)).toEqual(ROLE_COLORS.holds);
    v.selectPose("plank");
    v.setUseShown(true); // drives comes before the app's holds
    expect(colour(m, palette, abs)).toEqual(roleColor("drives", plank.drives!.rectus_abdominis_r));
  });

  it("paints the stretch by how far it goes beyond the threshold", () => {
    const { v, palette } = viewer(m);
    v.selectPose("front_split");
    v.setStretchShown(true);
    const hamstring = cellOf(m, "semitendinosus_r");
    expect(v.stretched.get(hamstring)).toBe(1);
    expect(colour(m, palette, hamstring)).toEqual(ROLE_COLORS.stretched);
    const psoas = cellOf(m, "psoas_major_l");
    expect(colour(m, palette, psoas)).toEqual(roleColor("stretched", v.stretched.get(psoas)));
    expect(v.stretched.get(psoas)).toBeLessThan(0.5);
  });
});

describe.skipIf(!meta)("the comparison of both models", () => {
  const m = meta!;
  const bone = (figure: Model, name: string) => figure.boneByName.get(name)!.quaternion;
  const same = (figures: { full: Model; lite: Model }, name: string) =>
    bone(figures.full, name).angleTo(bone(figures.lite, name));
  const elbow = (v: Viewer) => v.handles.find((h) => h.part === "elbow" && h.side === "r")!;

  it("shows both models, the full one first, and the solid view only", () => {
    const { v, figures, touched } = viewer(m);
    v.setMode("xray", 0.5);
    v.setCompare(true);
    expect([v.compare, v.variant, figures.full.scene.visible, figures.lite.scene.visible]).toEqual([
      true,
      "full",
      true,
      true,
    ]);
    expect(v.mode).toBe("normal"); // the lighter model has the solid view only
    expect(v.modes).toEqual(m.variants!.lite!.modes);
    expect(v.solidOnly).toBe(true);
    expect(() => v.setMode("xray")).toThrow(/comparison has no xray/);
    expect(() => v.setMode("isolate")).toThrow(/comparison has no isolate/);
    expect(v.shown).toEqual(["full", "lite"]);
    v.render();
    expect(touched.drawn.map((d) => [d.pane, d.figures])).toEqual([
      [0, ["full"]], // each pane draws its own figure
      [1, ["lite"]],
    ]);
    expect(figures.full.scene.visible && figures.lite.scene.visible).toBe(true); // both are on between frames
  });

  it("is left by choosing a model, from either model", () => {
    const { v, figures } = viewer(m, "lite");
    v.setCompare(true);
    expect([v.compare, v.variant]).toEqual([true, "full"]); // the full model is the reference
    v.setVariant("lite");
    expect([v.compare, v.variant, figures.full.scene.visible, figures.lite.scene.visible]).toEqual([
      false,
      "lite",
      false,
      true,
    ]);
    v.setCompare(true);
    v.setCompare(false);
    expect([v.compare, v.variant, figures.full.scene.visible, figures.lite.scene.visible]).toEqual([
      false,
      "full",
      true,
      false,
    ]);
    v.setMode("xray"); // the modes are back
    expect(v.mode).toBe("xray");
  });

  it("draws the full model whole, and gives the layers chosen back", () => {
    const { v, figures } = viewer(m);
    const shown = () => Object.values(figures.full.layers).map((l) => l.mesh.visible);
    v.setLayers({ bones: false });
    expect(shown()).toEqual([true, false]);
    v.setCompare(true);
    expect(shown()).toEqual([true, true]);
    v.setLayers({ muscles: false }); // chosen while it cannot show: kept, not drawn
    expect(shown()).toEqual([true, true]);
    expect([v.layers.bones, v.layers.muscles]).toEqual([false, false]);
    v.setVariant("full");
    expect(shown()).toEqual([false, false]);
  });

  it("puts both figures in every pose, clip frame and own pose", () => {
    const { v, figures } = viewer(m);
    v.setCompare(true);
    v.setPose({ clip: "turn", time: 1 });
    expect(bone(figures.full, "spine_01").angleTo(new THREE.Quaternion())).toBeGreaterThan(0.1);
    expect(same(figures, "spine_01")).toBeLessThan(1e-3);
    v.setPose({ pose: "rest" });
    expect(same(figures, "spine_01")).toBeLessThan(1e-6);
    v.setAngles({ upper_arm_r: { flexion: 40 } });
    expect(bone(figures.lite, "upper_arm_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(0.3);
    expect(same(figures, "upper_arm_r")).toBeLessThan(1e-6);
    expect(figures.lite.root.position.toArray()).toEqual(figures.full.root.position.toArray()); // set down alike
  });

  it("plays a clip on both", () => {
    const { v, figures } = viewer(m);
    v.setCompare(true);
    v.selectClip("turn");
    v.scrub(1.5);
    expect([v.time, same(figures, "spine_01") < 1e-3]).toEqual([1.5, true]); // a clip is in single precision
    v.setVariant("lite"); // and carries on, on one
    expect([v.clip, v.time]).toEqual(["turn", 1.5]);
  });

  it("draws every pane from the one camera", () => {
    const { v, touched, camera } = viewer(m);
    v.setCompare(true);
    v.render();
    camera.position.set(3, 1, 2); // the camera moves, whichever half turned it
    v.render();
    const [a, b, c, d] = touched.drawn;
    expect([a.camera === b.camera, b.camera === c.camera, c.camera === d.camera]).toEqual([true, true, true]);
    expect(c.position).toEqual([3, 1, 2]);
    expect(d.position).toEqual(c.position);
    expect(v.state().camera.position).toEqual([3, 1, 2]);
  });

  it("selects in both, whichever half is clicked", () => {
    const { v, click, pickers, palette, touched } = viewer(m);
    v.setCompare(true);
    const [a, b] = [cellOf(m, "sartorius_l"), cellOf(m, "iliacus_r")];
    click(a, 0);
    expect([...v.highlight]).toEqual([a]);
    click(b, 1);
    expect([...v.highlight]).toEqual([a, b]);
    click(b, 1); // toggled off, from the half it was picked in
    click(a, 1);
    expect([...v.highlight]).toEqual([]);
    expect(colour(m, palette, a)).not.toEqual([214, 48, 38]);
    click(a, 0);
    expect(colour(m, palette, a)).toEqual([214, 48, 38]); // one palette paints both models
    // the picker asked is the model's of the pane, and it draws that figure alone
    expect(touched.picks.at(-1)).toEqual(["full"]);
    click(a, 1);
    expect(touched.picks.at(-1)).toEqual(["lite"]);
    for (const p of [pickers.full, pickers.lite]) expect(p.sync).toHaveBeenCalled();
  });

  it("has a joint dragged in either half, and the other follows", () => {
    for (const pane of [0, 1]) {
      const { v, figures, touched } = viewer(m);
      v.setCompare(true);
      v.setAngles({});
      const before = v.state().angles;
      v.beginDrag(elbow(v).id, pane);
      v.dragTo(10, 10);
      v.endDrag();
      expect(touched.rays.at(-1)).toBe(pane); // the ray is the pane's
      expect(v.state().angles).not.toEqual(before);
      for (const name of ["upper_arm_r", "forearm_r"]) expect(same(figures, name)).toBeLessThan(1e-6);
      const moved = ["upper_arm_r", "forearm_r"].map((n) => bone(figures.lite, n).angleTo(new THREE.Quaternion()));
      expect(Math.max(...moved)).toBeGreaterThan(0.01); // the lighter one has turned too
    }
  });

  it("lists what the model drawn shows, or what either shows", () => {
    const { v } = viewer(m);
    expect(v.shown).toEqual(["full"]);
    v.setVariant("lite");
    expect(v.shown).toEqual(["lite"]);
  });

  describe("the camera", () => {
    const withBar = () => {
      const bar = new THREE.Group();
      bar.add(new THREE.Mesh(new THREE.BoxGeometry(2, 0.1, 0.1)));
      bar.position.set(0, 2.2, 0.5);
      return viewer(m, "full", new Map([["pullup_bar", bar]]));
    };

    it("is backed off once on entering, for the figure and the equipment of its setup", () => {
      const { v, touched } = withBar();
      v.setPose({ pose: "chin_up_hang" });
      v.setCompare(true);
      v.setCompare(true); // no change
      expect(touched.fits).toHaveLength(1);
      expect(touched.fits[0].min.x).toBeCloseTo(-1); // the ends of the bar
      expect(touched.fits[0].max.y).toBeCloseTo(2.25);
    });

    it("is left alone on leaving, on switching models and where no equipment is in the way", () => {
      const { v, touched } = withBar();
      v.setVariant("lite");
      v.setCompare(true); // from the lighter model: entering all the same
      v.setCompare(false);
      v.setVariant("full");
      expect(touched.fits).toHaveLength(1);
      expect(touched.fits[0].max.x).toBeLessThan(0.5); // no setup shown: the figure only
    });

    it("is the one a state records, also in the comparison", () => {
      const { v, touched } = withBar();
      v.setState({ compare: true, camera: { type: "perspective", position: [1, 2, 3], target: [0, 1, 0], fov: 35 } });
      expect([v.compare, touched.fits.length]).toEqual([true, 0]);
      v.setCompare(false);
      v.setState({ compare: true }); // a state without a camera enters like the button
      expect(touched.fits).toHaveLength(1);
    });
  });
});

// ---- holds of the own pose, placed on the surfaces the pipeline rests the figure with

describe.skipIf(!meta || !examples || !surfaces)("holds of the own pose", () => {
  const m = meta!;
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });
  const world = (v: Viewer) => v.rig.world(v.rig.solve(v.angles!), v.rootTranslation);
  const at = (v: Viewer, anchor: string) => v.placer.at(v.placer.anchors.get(anchor)!, world(v));
  const metres = (a: THREE.Vector3, b: THREE.Vector3) => a.distanceTo(b);

  it("holds an anchor on what is chosen, bends the legs to their held feet and keeps them there", () => {
    const { v } = posed();
    v.selectPose("squat_bottom");
    v.setTab("joints"); // taken over with its holds and its legs that reach
    expect(v.holds!.map((h) => h.anchor.name)).toEqual(["heel_r", "heel_l", "ball_r", "ball_l"]);
    expect(v.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(["heel_r", "ball_l"].map((a) => v.heldOn(a))).toEqual(["floor", "floor"]);
    const feet = ["heel_r", "ball_r", "heel_l", "ball_l"].map((a) => at(v, a));
    const hips = v.rootTranslation[1];
    v.setAngle("shin_r", "flexion", v.angles!.shin_r.flexion + 6);
    v.setAngle("shin_l", "flexion", v.angles!.shin_l.flexion + 6);
    expect(v.rootTranslation[1]).toBeLessThan(hips - 0.01); // sinks
    ["heel_r", "ball_r", "heel_l", "ball_l"].forEach((a, k) => expect(metres(at(v, a), feet[k]), a).toBeLessThan(1e-4));
    // a heel let go: that leg no longer reaches
    v.setHold("heel_r", null);
    expect([v.heldOn("heel_r"), v.canReach("thigh_r"), v.reach]).toEqual([null, false, ["thigh_l"]]);
    v.setReach("thigh_r", true); // refused
    expect(v.reach).toEqual(["thigh_l"]);
    v.setHold("heel_r", "pin");
    v.setReach("thigh_r", true);
    expect(v.reach).toEqual(["thigh_l", "thigh_r"]);
    expect(v.edited).toBe(true);
    v.resetPose();
    expect([v.heldOn("heel_r"), v.reach, v.edited]).toEqual(["floor", ["thigh_r", "thigh_l"], false]);
    v.letGo();
    expect([v.holds, v.reach]).toEqual([null, []]);
  });

  it("bends an arm to its held hand where its switch is on, and keeps the hand there", () => {
    const { v } = posed();
    v.selectPose("pike");
    v.setTab("joints"); // taken over with its holds and its arms that reach
    expect(v.arms).toEqual(["upper_arm_r", "upper_arm_l"]);
    expect(v.reach).toEqual(["upper_arm_r", "upper_arm_l"]);
    // a hand holds with one anchor; the legs need heel and ball, and only the balls are held
    expect(["upper_arm_r", "upper_arm_l", "thigh_r"].map((joint) => v.canReach(joint))).toEqual([true, true, false]);
    const palms = ["flat_palm_r", "flat_palm_l"].map((a) => at(v, a));
    const before = v.angles!.forearm_r?.flexion ?? 0;
    v.setAngle("forearm_r", "flexion", before + 2);
    v.setAngle("forearm_l", "flexion", (v.angles!.forearm_l?.flexion ?? 0) + 2);
    ["flat_palm_r", "flat_palm_l"].forEach((a, k) => expect(metres(at(v, a), palms[k]), a).toBeLessThan(1e-4));
    expect(v.angles!.forearm_r?.flexion ?? 0).not.toBe(before + 2); // the elbow is bent by what the hand needs

    // switched off, the arm stays as it is set and the hand goes with it
    v.setReach("upper_arm_r", false);
    expect(v.reach).toEqual(["upper_arm_l"]);
    v.setAngle("forearm_r", "flexion", (v.angles!.forearm_r?.flexion ?? 0) - 4);
    expect(metres(at(v, "flat_palm_r"), palms[0])).toBeGreaterThan(1e-3);
    v.setReach("upper_arm_r", true);
    expect(v.reach).toEqual(["upper_arm_l", "upper_arm_r"]);

    // a hand holds nothing, or two places: the switch is shut, and a hold let go ends the reach
    v.setHold("palm_r", "floor");
    expect([v.canReach("upper_arm_r"), v.reach]).toEqual([false, ["upper_arm_l"]]);
    v.setHold("palm_r", null);
    v.setHold("flat_palm_l", null);
    expect([v.canReach("upper_arm_l"), v.reach]).toEqual([false, []]);
    v.setReach("upper_arm_l", true); // refused
    expect(v.reach).toEqual([]);
  });
});

describe.skipIf(!meta)("what the panel and the keys ask of the viewer", () => {
  const m = meta!;

  it("steps a frame of the clip shown, paused, and stops at its ends", () => {
    const { v } = viewer(m);
    void v.selectClip("turn");
    v.scrub(1);
    v.togglePlay();
    v.stepFrame(1);
    expect([Math.round(v.time * FPS), v.playing]).toEqual([31, false]);
    v.stepFrame(-1);
    v.stepFrame(-1);
    expect(Math.round(v.time * FPS)).toBe(29);
    v.scrub(2);
    v.stepFrame(1);
    expect(v.time).toBe(2);
    v.scrub(0);
    v.stepFrame(-1);
    expect(v.time).toBe(0);
    v.closeClip();
    v.stepFrame(1); // no clip: nothing
    expect(v.clip).toBeNull();
  });

  it("reads the page in the language chosen, and remembers the tab", () => {
    const stored: Record<string, string> = {};
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored[key] ?? null,
      setItem: (key: string, value: string) => (stored[key] = value),
    });
    const { v } = viewer(m);
    v.setLang("de");
    expect(document.documentElement.lang).toBe("de");
    v.setTab("moves");
    expect(stored["hmr.tab"]).toBe("moves");
    expect(viewer(m).v.tab).toBe("moves");
  });
});
