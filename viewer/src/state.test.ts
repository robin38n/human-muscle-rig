import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { DebugState } from "./debug";
import type { Variant } from "./engine/meta";
import type { Model } from "./engine/model";
import { FPS } from "./engine/keys";
import { Materials } from "./engine/props";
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
    expect(v.figure.variant).toBe("full");
    expect(v.figure.hasLite).toBe(true);
    expect(v.modes).toEqual(["normal", "xray", "isolate"]);
    v.setVariant("lite");
    expect(v.modes).toEqual(m.variants!.lite!.modes);
    expect(v.figure.file).toBe("lite.glb");
  });

  it("shows one model at a time", () => {
    const { v, figures } = viewer(m);
    const shown = () => [figures.full.scene.visible, figures.lite.scene.visible];
    expect(shown()).toEqual([true, false]);
    v.setVariant("lite");
    expect([v.figure.variant, ...shown()]).toEqual(["lite", false, true]);
    v.setVariant("full");
    expect([v.figure.variant, ...shown()]).toEqual(["full", true, false]);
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
    expect([v.figure.clip, v.figure.time]).toEqual(["turn", 1]);
    expect(bone(figures.lite).angleTo(turned)).toBeLessThan(1e-3); // the same turn, to rounding
  });

  it("keeps an own pose when the model changes", () => {
    const { v } = viewer(m);
    v.figure.own.start({ upper_arm_r: { flexion: 40 } }, [0, 0.1, 0]);
    v.setVariant("lite");
    expect(v.state().angles).toEqual({ upper_arm_r: { flexion: 40 } });
    expect(v.figure.own.rootTranslation).toEqual([0, 0.1, 0]);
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

  describe.skipIf(!m?.layers.some((l) => l.cover))("skin and fat", () => {
    it.each([true, false])("places the body on the underlying layers with skin shown = %s", (skin) => {
      const { v } = viewer(m);
      v.setLayers({ skin, fat: skin });
      expect(v.figure.placer.pose(v.figure.rig.solve({}), {}).root[1]).toBeCloseTo(-0.05);
    });

    it("cuts out covered bones in solid mode alone and restores them in x-ray", () => {
      const { v, figures, palette } = viewer(m);
      const { bones, fat, skin } = figures.full.layers;
      expect([fat.mesh.visible, skin.mesh.visible]).toEqual([false, false]);
      v.setLayers({ fat: true });
      expect(bones.mesh.material).toBe(bones.cutout);
      expect(palette.image.data![cellOf(m, "humerus_r") * m.palette.cellPixels * 4 + 3]).toBe(0);
      v.setMode("xray");
      expect(bones.mesh.material).toBe(bones.opaque);
      v.setMode("normal");
      v.setLayers({ skin: true });
      expect([bones.mesh.visible, fat.mesh.visible, skin.mesh.visible]).toEqual([false, false, true]);
    });

    it("makes the whole lighter model pickable after viewing fat and restores the full model's mask", () => {
      const { v, palette, pickers } = viewer(m);
      const alpha = () => palette.image.data![cellOf(m, "latissimus_dorsi_r") * m.palette.cellPixels * 4 + 3];
      v.setLayers({ fat: true });
      expect(alpha()).toBe(0);
      v.setVariant("lite");
      expect(pickers.lite.sync).toHaveBeenCalledWith(palette);
      expect(alpha()).toBe(255);
      v.setVariant("full");
      expect(alpha()).toBe(0);
    });
  });

  describe.skipIf(!m?.plainHead)("the head without a face", () => {
    const shown = ({ layers }: Model) => m.plainHead!.layers.map((l) => l.id).filter((id) => layers[id].mesh.visible);

    it("stands under the cover and is skin where the skin shows", () => {
      const { v, figures } = viewer(m);
      expect([v.figure.head, shown(figures.full)]).toEqual(["face", []]);
      v.setHead("plain");
      expect([v.figure.head, shown(figures.full)]).toEqual(["plain", ["head"]]);
      v.setLayers({ fat: true });
      expect(shown(figures.full)).toEqual(["head"]);
      v.setLayers({ skin: true });
      expect(shown(figures.full)).toEqual(["head_skin"]);
      v.setCompare(true); // beside the lighter model, whose head is always plain, without the cover
      expect(shown(figures.full)).toEqual(["head"]);
      v.setCompare(false);
      v.setHead("face");
      expect(shown(figures.full)).toEqual([]);
    });

    it("goes with a state, and one that names no head leaves it as it is", () => {
      const { v } = viewer(m);
      v.setHead("plain");
      const state = v.state();
      expect(state.head).toBe("plain");
      const { v: other } = viewer(m);
      other.setState({ ...state });
      expect(other.figure.head).toBe("plain");
      other.setState({ mode: "normal" });
      expect(other.figure.head).toBe("plain");
    });

    it("is remembered when the user chooses it, not when a state or a tool asks for it", () => {
      const setItem = vi.fn();
      vi.stubGlobal("localStorage", { getItem: () => null, setItem });
      const { v } = viewer(m);
      v.setHead("plain", false);
      expect(setItem).not.toHaveBeenCalledWith("hmr.head", expect.anything());
      v.setHead("plain");
      expect(setItem).toHaveBeenCalledWith("hmr.head", expect.stringContaining("plain"));
    });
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
    expect(v.figure.use).toBeNull();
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
    expect(v.figure.pose).toBeNull();
    expect(v.figure.useFrom).toEqual({ kind: "pose", name: "plank" });
    expect(colour(m, palette, abs)).toEqual(roleColor("drives", plank.drives!.rectus_abdominis_r));
    const state = v.state();
    expect(state.use).toBe(true);
    expect(state.useFrom).toEqual({ kind: "pose", name: "plank" });

    const other = viewer(m);
    other.v.setState(JSON.parse(JSON.stringify(state)) as DebugState);
    expect(other.v.figure.useFrom).toEqual({ kind: "pose", name: "plank" });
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
    expect(v.figure.stretched.get(hamstring)).toBe(1);
    expect(colour(m, palette, hamstring)).toEqual(ROLE_COLORS.stretched);
    const psoas = cellOf(m, "psoas_major_l");
    expect(colour(m, palette, psoas)).toEqual(roleColor("stretched", v.figure.stretched.get(psoas)));
    expect(v.figure.stretched.get(psoas)).toBeLessThan(0.5);
  });
});

describe.skipIf(!meta)("the shadow on the floor", () => {
  const m = meta!;

  it("is drawn anew once for what changes on the stage, and not for a turn", () => {
    const { v, touched } = viewer(m, "full", new Map([["crate", new THREE.Group()]]));
    const shadows = (change: () => unknown) => {
      v.render();
      const before = touched.shadows;
      change();
      v.render();
      v.render();
      return touched.shadows - before;
    };
    for (let i = 0; i < 10; i++) expect(shadows(() => v.navigate({ kind: "orbit", left: 0.3, up: 0.02 }))).toBe(0);
    for (const change of [
      () => v.selectPose("plank"),
      () => v.setPose({ clip: "turn", time: 1 }),
      () => v.scrub(1.5),
      () => v.setOtherSide(true),
      () => v.setLayers({ bones: false }),
      () => v.setHidden([cellOf(m, "iliacus_r")]),
      () => v.showAll(),
      () => v.setMode("isolate"),
      () => v.figure.own.start({ upper_arm_r: { flexion: 40 } }, [0, 0, 0]),
      () => v.figure.putOn("crate"),
      () => v.setVariant("lite"),
    ])
      expect(shadows(change), `${change}`).toBe(1);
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
    expect([v.compare, v.figure.variant, figures.full.scene.visible, figures.lite.scene.visible]).toEqual([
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
    expect(v.figure.shown).toEqual(["full", "lite"]);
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
    expect([v.compare, v.figure.variant]).toEqual([true, "full"]); // the full model is the reference
    v.setVariant("lite");
    expect([v.compare, v.figure.variant, figures.full.scene.visible, figures.lite.scene.visible]).toEqual([
      false,
      "lite",
      false,
      true,
    ]);
    v.setCompare(true);
    v.setCompare(false);
    expect([v.compare, v.figure.variant, figures.full.scene.visible, figures.lite.scene.visible]).toEqual([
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
    const shown = () => [figures.full.layers.muscles.mesh.visible, figures.full.layers.bones.mesh.visible];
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
    v.figure.own.start({ upper_arm_r: { flexion: 40 } }, v.figure.own.rootTranslation, { place: true });
    expect(bone(figures.lite, "upper_arm_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(0.3);
    expect(same(figures, "upper_arm_r")).toBeLessThan(1e-6);
    expect(figures.lite.root.position.toArray()).toEqual(figures.full.root.position.toArray()); // set down alike
  });

  it("plays a clip on both", () => {
    const { v, figures } = viewer(m);
    v.setCompare(true);
    v.selectClip("turn");
    v.scrub(1.5);
    expect([v.figure.time, same(figures, "spine_01") < 1e-3]).toEqual([1.5, true]); // a clip is in single precision
    v.setVariant("lite"); // and carries on, on one
    expect([v.figure.clip, v.figure.time]).toEqual(["turn", 1.5]);
  });

  it("draws every pane from the one camera", () => {
    const { v, touched } = viewer(m);
    v.setCompare(true);
    v.render();
    // the camera moves, whichever half turned it
    v.setState({ camera: { type: "perspective", position: [3, 1, 2], target: [0, 1, 0], fov: 35 } });
    v.render();
    const [a, b, c, d] = touched.drawn;
    expect([a.camera === b.camera, b.camera === c.camera, c.camera === d.camera]).toEqual([true, true, true]);
    expect(c.position).toEqual([3, 1, 2].map((x) => expect.closeTo(x, 9)));
    expect(d.position).toEqual(c.position);
    expect(v.state().camera.position).toEqual(c.position);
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
      v.figure.own.start({}, v.figure.own.rootTranslation, { place: true });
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
    expect(v.figure.shown).toEqual(["full"]);
    v.setVariant("lite");
    expect(v.figure.shown).toEqual(["lite"]);
  });

  describe("the camera", () => {
    it("is backed off on entering where a half would cut the figure, and comes back on leaving", () => {
      const { v, view, whole } = viewer(m);
      v.selectPose("t_pose");
      const alone = view.sight.span;
      v.setCompare(true);
      expect(whole()).toBe(true);
      expect(view.sight.span).toBeGreaterThan(1.2 * alone); // a half is too narrow for the arms
      const split = view.sight.span;
      v.setCompare(true); // no change
      expect(view.sight.span).toBe(split);
      v.setCompare(false);
      expect(view.sight.span).toBeCloseTo(alone);
    });

    it("keeps a close-up, which is chosen to cut the figure", () => {
      const { v, view } = viewer(m);
      v.navigate({ kind: "zoom", factor: 5 });
      const close = { ...view.sight };
      v.setCompare(true);
      expect(view.sight).toEqual(close);
    });

    it("is the one a state records, also in the comparison", () => {
      const { v } = viewer(m);
      v.setState({ compare: true, camera: { type: "perspective", position: [1, 2, 3], target: [0, 1, 0], fov: 35 } });
      expect(v.compare).toBe(true);
      expect(v.state().camera.position).toEqual([1, 2, 3].map((x) => expect.closeTo(x, 9)));
    });
  });
});

// ---- holds of the own pose, placed on the surfaces the pipeline rests the figure with

describe.skipIf(!meta || !examples || !surfaces)("holds of the own pose", () => {
  const m = meta!;
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });

  // the rule is the own pose's (state/own.test.ts); here what the panel and a pasted state ask of it
  it("holds an anchor on what is chosen, switches the limbs that reach, undoes, resets and lets go", async () => {
    const { v } = posed();
    v.selectPose("squat_bottom");
    v.setTab("joints"); // taken over with its holds and its legs that reach
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.reach]).toEqual(["floor", ["thigh_r", "thigh_l"]]);
    v.figure.setHold("heel_r", null);
    v.figure.own.setReach("thigh_r", true); // refused: its heel is free
    expect([v.figure.own.reach, v.figure.own.edited]).toEqual([["thigh_l"], true]);
    v.undo();
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.reach]).toEqual(["floor", ["thigh_r", "thigh_l"]]);
    v.figure.setHold("heel_r", "pin");
    v.figure.own.reset();
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.edited]).toEqual(["floor", false]);
    // a pasted state's legs reach only where their feet are held
    const { hold, ...state } = v.state();
    await v.setState({ ...state, hold: { heel_l: hold!.heel_l, ball_l: hold!.ball_l } });
    expect(v.figure.own.reach).toEqual(["thigh_l"]);
    v.figure.own.letGo();
    expect([v.figure.own.holds, v.figure.own.reach]).toEqual([null, []]);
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
    expect([Math.round(v.figure.time * FPS), v.playing]).toEqual([31, false]);
    v.stepFrame(-1);
    v.stepFrame(-1);
    expect(Math.round(v.figure.time * FPS)).toBe(29);
    v.scrub(2);
    v.stepFrame(1);
    expect(v.figure.time).toBe(2);
    v.scrub(0);
    v.stepFrame(-1);
    expect(v.figure.time).toBe(0);
    v.closeClip();
    v.stepFrame(1); // no clip: nothing
    expect(v.figure.clip).toBeNull();
  });

  it("resets all to a first visit but what was chosen to look at, and gives back all but the view in one step", () => {
    const { v, view } = viewer(m);
    const { v: first, view: start } = viewer(m);
    for (const each of [v, first]) {
      void each.selectClip("turn");
      each.scrub(1);
    }
    first.resetView();
    v.setTheme("dark");
    v.setHead("plain", false);
    v.setHighlight([cellOf(m, "rectus_abdominis_r")]);
    v.setHidden([cellOf(m, "soleus_r"), cellOf(m, "soleus_l")]);
    v.setMode("xray", 0.6);
    v.setLayers({ skin: true, bones: false });
    v.setUseShown(true);
    v.setOtherSide(true);
    v.setScene({ centre: "on" });
    v.navigate({ kind: "orbit", left: 1, up: 0.3 });
    const drawn = (v: Viewer) => ({
      ...{
        highlight: [...v.highlight],
        hidden: [...v.hidden],
        mode: v.mode,
        opacity: v.opacity,
        layers: { ...v.layers },
      },
      ...{ useShown: v.useShown, stretchShown: v.stretchShown, otherSide: v.otherSide, centre: v.centre },
    });
    const looked = ({ figure, head, theme }: Viewer) => [figure.clip, figure.time, figure.variant, head, theme];
    const [before, chosen] = [drawn(v), looked(v)];
    v.resetAll();
    v.resetAll(); // nothing left to reset, and so no step
    expect(drawn(v)).toEqual(drawn(first));
    expect(looked(v)).toEqual(chosen);
    for (const part of ["azimuth", "elevation", "span"] as const) {
      expect(view.sight[part]).toBeCloseTo(start.sight[part], 3);
    }
    expect([v.undo(), drawn(v), v.undo()]).toEqual([true, before, false]);
  });

  describe("what the equipment's metal reflects", () => {
    const steel = { color: [172, 175, 180] as [number, number, number], metalness: 1, roughness: 0.4 };
    const room = new THREE.Texture();
    // the bar's metal, and the view asked for the room: at once, or made ahead
    const barred = () => {
      const materials = new Materials({ steel });
      const w = viewer(m, "full", new Map([["bar", new THREE.Group()]]), { materials });
      const [soon, now, prepare] = [vi.fn(async () => {}), vi.fn(() => room), vi.fn(async () => {})];
      Object.assign(w.view, { expectRoom: soon, room: now, prepare });
      w.v.setTheme("dark");
      return { ...w, metal: materials.of("steel"), soon, now, prepare };
    };

    it("is made as some comes on stage", () => {
      const { v, metal, now } = barred();
      expect([metal.envMap, now.mock.calls.length]).toEqual([null, 0]);
      v.figure.showSetup("bar");
      expect(metal.envMap).toBe(room);
    });

    it("is made ahead as a list opens, and then what the equipment is drawn with", async () => {
      const { v, metal, soon, now, prepare } = barred();
      const ready = v.expectEquipment();
      expect([soon.mock.calls.length, now.mock.calls.length]).toEqual([1, 0]); // the page goes on
      await ready;
      expect(metal.envMap).toBe(room);
      expect(prepare.mock.calls).toEqual([[v.figure.setups.get("bar")]]);
    });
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
