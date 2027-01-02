import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import type { DebugState } from "./debug";
import type { Variant } from "./engine/meta";
import type { Model } from "./engine/model";
import { FPS } from "./engine/keys";
import { Materials } from "./engine/props";
import { ROLE_COLORS, roleColor } from "./engine/roles";
import type { Viewer } from "./state.svelte";
import { cellOf, colour, examples, meta, running, stubBrowser, surfaces, viewer } from "./state/harness";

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

  it("knows no pose, clip or layer by the name of what every object inherits", async () => {
    const { v } = viewer(m);
    const layers = Object.keys(v.layers);
    for (const name of ["toString", "constructor", "__proto__"]) {
      expect(() => v.setPose({ pose: name })).toThrow(`unknown pose ${name}`);
      expect([v.figure.has({ pose: name }), v.figure.has({ clip: { name, time: 0 } })]).toEqual([false, false]);
      v.setLayers({ [name]: true });
    }
    expect(Object.keys(v.layers)).toEqual(layers);
  });

  it("falls back to solid on the way to the lighter model and refuses the other modes there", () => {
    const { v } = viewer(m);
    v.setMode("xray", 0.5);
    v.setHighlight([cellOf(m, "iliacus_r")]);
    v.setVariant("lite");
    expect(v.mode).toBe("normal");
    expect([...v.highlight]).toEqual([cellOf(m, "iliacus_r")]);
    expect(() => v.setMode("xray")).toThrow(/lite model has no xray/);
    expect(() => v.setMode("isolate")).toThrow(/lite model has no isolate/);
    v.setMode("normal");
    v.setVariant("full");
    v.setMode("isolate");
    expect(v.mode).toBe("isolate");
  });

  it("puts the other model in the pose and at the time of the clip shown", () => {
    const { v, figures } = viewer(m);
    const bone = (figure: Model) => figure.boneByName.get("spine_01")!.quaternion;
    v.setPose({ clip: "turn", time: 1 });
    const turned = bone(figures.full).clone();
    expect(turned.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.1);
    expect(bone(figures.lite).angleTo(new THREE.Quaternion())).toBe(0);
    v.setVariant("lite");
    expect([v.figure.clip, v.figure.time]).toEqual(["turn", 1]);
    expect(bone(figures.lite).angleTo(turned)).toBeLessThan(1e-3);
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

  describe.skipIf(!m?.face)("the head without a face", () => {
    const face = ["face_muscles", "face_bones", "face_connective", "face_shell"];
    const shown = ({ layers }: Model) => m.face!.layers.filter((l) => layers[l.id].mesh.visible).map((l) => l.id);

    it("has none of the face's parts, each of which shows with its layer", () => {
      const { v, figures } = viewer(m);
      expect([v.figure.head, shown(figures.full)]).toEqual(["face", face]);
      v.setHead("plain");
      expect([v.figure.head, shown(figures.full)]).toEqual(["plain", []]);
      v.setCompare(true);
      expect(shown(figures.full)).toEqual([]);
      v.setCompare(false);
      v.setHead("face");
      v.setLayers({ muscles: false });
      expect(shown(figures.full)).toEqual(face.slice(1));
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
        expect(colour(m, palette, patch.cell)).toEqual(colour(m, palette, cover));
        v.setHighlight([deep]);
        expect(colour(m, palette, patch.cell)).toEqual([214, 48, 38]);
      }
    });

    it("shows no role of a deep structure", () => {
      const { v, palette } = viewer(m);
      v.setRoles({ drives: patch.deep });
      expect(colour(m, palette, patch.cell)).toEqual(colour(m, palette, cover));
    });

    it("copies its covering cell on the veil of the x-ray view, so that nothing bleeds into it", () => {
      const { v, palette, veilPalette } = viewer(m);
      v.setMode("xray", 0.3);
      v.setHighlight([deep]);
      expect(colour(m, veilPalette, patch.cell)).toEqual(colour(m, veilPalette, cover));
      expect(colour(m, palette, patch.cell)).toEqual(colour(m, palette, cover));
    });

    it("is selected by a click as the covering structure, and cleared as the highlighted ones", () => {
      const { v, click } = viewer(m);
      click(patch.cell);
      expect([...v.highlight]).toEqual([cover]);
      click(patch.cell);
      expect([...v.highlight]).toEqual([]);
      v.setHighlight([deep]);
      click(patch.cell);
      expect([...v.highlight]).toEqual([]);
      click(null);
      expect([...v.highlight]).toEqual([]);
    });
  });
});

describe.skipIf(!meta)("the deep muscles shown through what covers them", () => {
  if (!meta) return;
  const m = meta;
  const { cellPixels } = m.palette;
  const out = ({ image }: THREE.DataTexture) =>
    m.structures.filter((s) => (image.data as Uint8Array)[4 * s.cell * cellPixels + 3] === 0).map((s) => s.id);
  const covers = (...deep: string[]) =>
    m.structures
      .filter((s) => m.patches!.some((p) => p.covering === s.id && p.deep.some((id) => deep.includes(id))))
      .map((s) => s.id);
  const all = covers(...m.patches!.flatMap((p) => p.deep));

  it("makes glass of what covers those in use, and of nothing once it is off", () => {
    const { v, palette, veilPalette } = viewer(m);
    v.setRoles({ holds: ["supraspinatus_r"], stretched: ["rhomboids_r"] });
    v.setDeepShown(true);
    const glass = covers("supraspinatus_r");
    expect(glass).toContain("trapezius_middle_r");
    expect(out(palette)).toEqual(glass);
    expect(out(veilPalette)).toEqual(m.structures.map((s) => s.id).filter((id) => !glass.includes(id)));
    v.setDeepShown(false);
    expect(out(palette)).toEqual([]);
  });

  it("takes what covers a highlighted one too, and all covers where no deep muscle is asked for", () => {
    const { v, palette } = viewer(m);
    v.setDeepShown(true);
    expect(out(palette)).toEqual(all);
    v.setHighlight([cellOf(m, "piriformis_r")]);
    expect(out(palette)).toEqual(covers("piriformis_r"));
  });

  it("keeps solid what is highlighted itself", () => {
    const { v, palette } = viewer(m);
    v.setDeepShown(true);
    v.setHighlight(["rhomboids_r", "trapezius_middle_r"].map((id) => cellOf(m, id)));
    expect(out(palette)).toEqual(covers("rhomboids_r").filter((id) => id !== "trapezius_middle_r"));
  });

  it("is of the full model's solid view alone", () => {
    const { v, palette } = viewer(m);
    v.setDeepShown(true);
    v.setVariant("lite");
    expect(out(palette)).toEqual([]);
    v.setCompare(true);
    expect(out(palette)).toEqual([]);
    v.setVariant("full");
    expect(out(palette)).toEqual(all);
  });

  it("is in a copied state where it is on, and off after a whole one without it", () => {
    const { v } = viewer(m);
    const off = JSON.parse(v.stateText()) as DebugState;
    v.setDeepShown(true);
    const on = JSON.parse(v.stateText()) as DebugState;
    expect([off.deep, on.deep]).toEqual([undefined, true]);
    void v.setState(off);
    expect(v.deepShown).toBe(false);
    void v.setState(on);
    void v.setState({ highlight: [] });
    expect(v.deepShown).toBe(true);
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
    v.setUseGiven(true);
    v.setUseShown(true);
    expect(colour(m, palette, abs)).toEqual(roleColor("drives", plank.drives!.rectus_abdominis_r));
    expect(colour(m, palette, erector)).toEqual(roleColor("assists", plank.assists!.erector_spinae_r));
    v.selectPose("front_split");
    expect(v.figure.use).toBeNull();
    expect(colour(m, palette, abs)).toEqual(plain);
    v.selectPose("plank");
    v.setUseShown(false);
    expect(colour(m, palette, abs)).toEqual(plain);
  });

  it("keeps the data of the pose an own pose was taken over from, and records it", () => {
    const { v, palette } = viewer(m);
    v.selectPose("plank");
    v.setUseGiven(true);
    v.setUseShown(true);
    v.setTab("joints");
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
    v.setUseGiven(true);
    v.setUseShown(true);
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

describe.skipIf(!meta)("the shade on the figure", () => {
  it("asks less of a graphics card that falls behind, step by step down to the baked one, and says so in a state", () => {
    const { v, card } = viewer(meta!);
    const frame = running({ v });
    frame(16, 30);
    const turn = (ms: number) => {
      const seen = new Set<string>();
      for (let i = 0; i < 80; i++) {
        v.navigate({ kind: "orbit", left: 0.01, up: 0 });
        frame(ms);
        seen.add(v.scene.shading);
      }
      return [...seen];
    };
    expect(turn(16)).toEqual(["fine"]);
    expect(turn(50)).toEqual(["fine"]);
    card.busy = true;
    expect(turn(50)).toEqual(["fine", "coarse", "baked"]);
    expect(v.state().scene!.shading).toBe("baked");
  });

  it("stays as a state has it, however slow the card is", async () => {
    const { v, card } = viewer(meta!);
    const frame = running({ v });
    frame(16, 30);
    card.busy = true;
    await v.setState({ scene: { ...v.state().scene!, shading: "fine" } });
    for (let i = 0; i < 60; i++) (v.navigate({ kind: "orbit", left: 0.01, up: 0 }), frame(50));
    expect(v.scene.shading).toBe("fine");
  });

  it("is the baked one in the pictures of the checks", () => {
    const { v } = viewer(meta!);
    expect(v.scene.shading).toBe("fine");
    v.setUiVisible(false);
    expect(v.scene.shading).toBe("baked");
    v.setUiVisible(true);
    expect(v.scene.shading).toBe("fine");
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
    expect(v.mode).toBe("normal");
    expect(v.modes).toEqual(m.variants!.lite!.modes);
    expect(v.solidOnly).toBe(true);
    expect(() => v.setMode("xray")).toThrow(/comparison has no xray/);
    expect(() => v.setMode("isolate")).toThrow(/comparison has no isolate/);
    expect(v.figure.shown).toEqual(["full", "lite"]);
    v.render();
    expect(touched.drawn.map((d) => [d.pane, d.figures])).toEqual([
      [0, ["full"]],
      [1, ["lite"]],
    ]);
    expect(figures.full.scene.visible && figures.lite.scene.visible).toBe(true);
  });

  it("is left by choosing a model, from either model", () => {
    const { v, figures } = viewer(m, "lite");
    v.setCompare(true);
    expect([v.compare, v.figure.variant]).toEqual([true, "full"]);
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
    v.setMode("xray");
    expect(v.mode).toBe("xray");
  });

  it("draws the full model whole, and gives the layers chosen back", () => {
    const { v, figures } = viewer(m);
    const shown = () => [figures.full.layers.muscles.mesh.visible, figures.full.layers.bones.mesh.visible];
    v.setLayers({ bones: false });
    expect(shown()).toEqual([true, false]);
    v.setCompare(true);
    expect(shown()).toEqual([true, true]);
    v.setLayers({ muscles: false });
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
    expect(figures.lite.root.position.toArray()).toEqual(figures.full.root.position.toArray());
  });

  it("plays a clip on both", () => {
    const { v, figures } = viewer(m);
    v.setCompare(true);
    v.selectClip("turn");
    v.scrub(1.5);
    expect([v.figure.time, same(figures, "spine_01") < 1e-3]).toEqual([1.5, true]);
    v.setVariant("lite");
    expect([v.figure.clip, v.figure.time]).toEqual(["turn", 1.5]);
  });

  it("draws every pane from the one camera", () => {
    const { v, touched } = viewer(m);
    v.setCompare(true);
    v.render();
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
    click(b, 1);
    click(a, 1);
    expect([...v.highlight]).toEqual([]);
    expect(colour(m, palette, a)).not.toEqual([214, 48, 38]);
    click(a, 0);
    expect(colour(m, palette, a)).toEqual([214, 48, 38]);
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
      expect(touched.rays.at(-1)).toBe(pane);
      expect(v.state().angles).not.toEqual(before);
      for (const name of ["upper_arm_r", "forearm_r"]) expect(same(figures, name)).toBeLessThan(1e-6);
      const moved = ["upper_arm_r", "forearm_r"].map((n) => bone(figures.lite, n).angleTo(new THREE.Quaternion()));
      expect(Math.max(...moved)).toBeGreaterThan(0.01);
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
      expect(view.sight.span).toBeGreaterThan(1.2 * alone);
      const split = view.sight.span;
      v.setCompare(true);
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

describe.skipIf(!meta || !examples || !surfaces)("holds of the own pose", () => {
  const m = meta!;
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });

  it("holds an anchor on what is chosen, switches the limbs that reach, undoes, resets and lets go", async () => {
    const { v } = posed();
    v.selectPose("squat_bottom");
    v.setTab("joints");
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.reach]).toEqual(["floor", ["thigh_r", "thigh_l"]]);
    v.figure.setHold("heel_r", null);
    v.figure.own.setReach("thigh_r", true);
    expect([v.figure.own.reach, v.figure.own.edited]).toEqual([["thigh_l"], true]);
    v.undo();
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.reach]).toEqual(["floor", ["thigh_r", "thigh_l"]]);
    v.figure.setHold("heel_r", "pin");
    v.figure.own.reset();
    expect([v.figure.own.heldOn("heel_r"), v.figure.own.edited]).toEqual(["floor", false]);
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
    v.stepFrame(1);
    expect(v.figure.clip).toBeNull();
  });

  it("ends a drag as the joints are left or the interface is hidden, and drags nothing after that", () => {
    for (const leave of [(v: Viewer) => v.setTab("poses"), (v: Viewer) => v.setUiVisible(false)]) {
      const { v } = viewer(m);
      v.setTab("joints");
      v.beginDrag("elbow_r");
      v.dragTo(10, 10);
      expect(v.dragging).toBe(true);
      leave(v);
      const { angles } = v.figure.own;
      v.dragTo(200, 200);
      expect([v.dragging, v.figure.own.angles]).toEqual([false, angles]);
    }
  });

  it("goes on drawing after a frame that failed, and never skips far ahead in a clip", () => {
    const shown = viewer(m);
    const { v } = shown;
    void v.selectClip("turn");
    v.speed = 0.5;
    const step = running(shown);
    vi.spyOn(v, "render").mockImplementationOnce(() => {
      throw new Error("a shader was lost");
    });
    expect(() => step()).toThrow("a shader was lost");
    const [drawn, { time }] = [v.drawn, v.figure];
    step();
    expect([v.drawn > drawn, v.figure.time > time]).toEqual([true, true]);
    const before = v.figure.time;
    step(60_000);
    expect(v.figure.time).toBeCloseTo(before + 0.5 * 0.25, 6);
  });

  it("leaves what is shown as it is where a clip is asked for that it has not", () => {
    const { v } = viewer(m);
    v.selectPose("plank");
    for (const clip of ["leap", "toString"]) expect(() => v.figure.applyPose(clip, 0)).toThrow(`unknown clip ${clip}`);
    expect([v.figure.clip, v.figure.pose]).toEqual([null, "plank"]);
  });

  it("takes only the marks of a state that lie somewhere", async () => {
    const { v } = viewer(m);
    const mark = { structure: "femur_r", layer: "bones", vertex: 3, rest: [0, 1, 0], point: [0.1, 1, 0] };
    const nowhere = [undefined, [1, 2], [null, 1, 2], "abc"].map((point) => ({ ...mark, point }));
    const marks = [mark, null, ...nowhere];
    await v.setState({ marks } as unknown as Partial<DebugState>);
    expect(v.marks).toEqual([mark]);
    expect(() => v.render()).not.toThrow();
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
    v.setLayers({ bones: false });
    v.setUseGiven(true);
    v.setUseShown(true);
    v.setDeepShown(true);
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
      ...{ useShown: v.useShown, useGiven: v.useGiven, stretchShown: v.stretchShown, deepShown: v.deepShown },
      ...{ otherSide: v.otherSide, centre: v.centre },
    });
    const looked = ({ figure, head, theme }: Viewer) => [figure.clip, figure.time, figure.variant, head, theme];
    const [before, chosen] = [drawn(v), looked(v)];
    v.resetAll();
    v.resetAll();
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
      expect([soon.mock.calls.length, now.mock.calls.length]).toEqual([1, 0]);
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

describe.skipIf(!meta)("a canvas of another size", () => {
  it("is drawn before the page is painted", () => {
    let resized = () => {};
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(run: () => void) {
          resized = run;
        }
        observe() {}
      },
    );
    const made = viewer(meta!);
    running(made);
    const before = made.v.drawn;
    Object.assign(made.canvas, { clientWidth: 500, clientHeight: 400 });
    resized();
    expect(made.v.drawn).toBe(before + 1);
  });
});
