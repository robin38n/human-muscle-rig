import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { type DebugState, nameOf } from "./debug";
import type { Skin, Surface } from "./engine/holds";
import type { Meta, MotionFile, Variant, Vec3 } from "./engine/meta";
import type { Model } from "./engine/model";
import { panesOf } from "./engine/panes";
import { createPaletteTexture } from "./engine/palette";
import type { Picker } from "./engine/pick";
import { ROLE_COLORS, roleColor } from "./engine/roles";
import type { View } from "./engine/view";
import { FPS } from "./engine/keys";
import { Viewer } from "./state.svelte";

// The built model's metadata (run the pipeline first); these tests skip without it. The viewer runs here
// without a GPU: figures without meshes, a view and pickers that only keep count.
const path = new URL("../../dist/human-muscle-rig.json", import.meta.url);
const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

beforeEach(() => {
  vi.stubGlobal("localStorage", { getItem: () => null, setItem: () => {} });
  vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: () => {} }));
  vi.stubGlobal("document", { documentElement: { dataset: {}, classList: { toggle: () => {} } } });
});
afterEach(() => vi.unstubAllGlobals());

// A skeleton with the metadata's joint names, a clip that turns one bone, and one fake layer per id.
function figure(meta: Meta, layers: string[]): Model {
  const bones = meta.joints.map((j) => Object.assign(new THREE.Bone(), { name: j.name }));
  const scene = new THREE.Group();
  scene.add(...bones);
  const turn = new THREE.QuaternionKeyframeTrack(
    "spine_01.quaternion",
    [0, 2],
    [0, 0, 0, 1, ...new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), 1).toArray()],
  );
  // a mesh of one vertex 5 cm above the floor, for setting the figure down
  const fake = () => ({
    visible: true,
    skeleton: { update() {} },
    geometry: { attributes: { position: { count: 1 } } },
    getVertexPosition: (_: number, v: THREE.Vector3) => v.set(0, 0.05, 0),
    localToWorld: (v: THREE.Vector3) => v,
  });
  return {
    scene,
    layers: Object.fromEntries(
      layers.map((id) => [id, { id, visible: true, mesh: fake(), prepassMesh: fake(), veilMesh: fake(), veil: {} }]),
    ),
    bones,
    rest: bones.map((b) => ({ p: b.position.clone(), q: b.quaternion.clone(), s: b.scale.clone() })),
    boneByName: new Map(bones.map((b) => [b.name, b])),
    root: bones[0],
    mixer: new THREE.AnimationMixer(scene),
    clips: new Map([["turn", new THREE.AnimationClip("turn", 2, [turn])]]),
  } as unknown as Model;
}

// A view that records what it is asked to draw: for each pane, the camera and which figures were on.
function viewer(
  meta: Meta,
  start: Variant = "full",
  setups = new Map<string, THREE.Group>(),
  more: { motion?: MotionFile; surface?: Surface; library?: { name: string; text: string }[] } = {},
) {
  const figures = { full: figure(meta, ["muscles", "bones"]), lite: figure(meta, ["body"]) };
  const on = () => (["full", "lite"] as const).filter((v) => figures[v].scene.visible);
  let split = false;
  const touched = {
    pane: 0,
    rays: [] as (number | undefined)[],
    picks: [] as Variant[][],
    drawn: [] as Drawn[],
    fits: [] as THREE.Box3[],
  };
  let bounds = () => new THREE.Box3();
  const camera = new THREE.PerspectiveCamera();
  const view = {
    state: { dirty: false, camera },
    controls: { enabled: true },
    camera: () => ({ type: "perspective", position: camera.position.toArray(), target: [0, 1, 0], fov: 35 }),
    shotView: () => ({ azimuth: 0, elevation: 0, center: [0, 1, 0], height: 2 }),
    split: (on: boolean) => (split = on),
    setBounds: (b: () => THREE.Box3) => (bounds = b),
    fitBack: () => touched.fits.push(bounds()), // what the view would keep whole
    panes: () => panesOf(100, 100, split),
    paneAt: () => touched.pane,
    pixel: () => ({ x: 0, y: 0, width: 1, height: 1 }),
    ray: (_x: number, _y: number, pane?: number) => {
      touched.rays.push(pane);
      return new THREE.Ray(new THREE.Vector3(0.9, 1.4, 5), new THREE.Vector3(0, 0, -1));
    },
    project: (points: unknown[]) => points.map(() => [0, 0]),
    render(each?: (pane: number) => void) {
      view.panes().forEach((_, pane) => {
        each?.(pane);
        touched.drawn.push({ pane, camera: view.state.camera, position: camera.position.toArray(), figures: on() });
      });
    },
    resize() {},
    setLook() {},
    setCamera() {},
  } as unknown as View;
  const hits: Record<Variant, number | null> = { full: null, lite: null };
  const picker = (v: Variant): Picker => ({
    sync: vi.fn(),
    cell: () => (touched.picks.push(on()), hits[v]),
  });
  const pickers = { full: picker("full"), lite: picker("lite") };
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette);
  const v = new Viewer({
    meta,
    files: { full: "full.glb", lite: "lite.glb" },
    canvas: { clientWidth: 100, clientHeight: 100 } as HTMLCanvasElement,
    figures,
    setups,
    view,
    palette,
    veilPalette,
    pickers,
    start,
    ...more,
  });
  return {
    v,
    figures,
    pickers,
    palette,
    veilPalette,
    touched,
    camera,
    // a click in a pane, where the picker of the model drawn there finds `cell`
    click: (cell: number | null, pane = 0) => {
      touched.pane = pane;
      hits[v.compare ? (["full", "lite"] as const)[pane] : v.variant] = cell;
      v.click(0, 0);
    },
  };
}

interface Drawn {
  pane: number;
  camera: THREE.Camera;
  position: number[];
  figures: Variant[];
}

const cellOf = (meta: Meta, id: string) => meta.structures.find((s) => s.id === id)!.cell;

// RGB of a cell at full shade (the last row), from a palette texture.
function colour(meta: Meta, texture: THREE.DataTexture, cell: number) {
  const { width, rows, cellPixels } = meta.palette;
  const i = ((rows - 1) * width + cell * cellPixels) * 4;
  return [...(texture.image.data as Uint8Array).slice(i, i + 3)];
}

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

  describe("the debug state", () => {
    it("records the model drawn", () => {
      const { v } = viewer(m);
      expect(v.state().variant).toBe("full");
      v.setVariant("lite");
      const state = JSON.parse(v.stateText()) as DebugState;
      expect(state.variant).toBe("lite");
      expect(state.model.file).toBe("lite.glb");
      expect(state.mode).toBe("normal");
    });

    it("rebuilds the model, the pose and the highlight on another viewer", () => {
      const first = viewer(m).v;
      first.setVariant("lite");
      first.setPose({ clip: "turn", time: 1.5 });
      first.setHighlight([cellOf(m, "gluteus_minimus_r"), cellOf(m, "sartorius_l")]);
      const state = JSON.parse(first.stateText()) as DebugState;

      const second = viewer(m).v;
      second.setMode("xray");
      second.setState(state);
      expect(second.variant).toBe("lite");
      expect(second.mode).toBe("normal");
      expect(second.clip).toBe("turn");
      expect(second.time).toBe(1.5);
      expect(JSON.parse(second.stateText())).toEqual(state);
    });

    it("goes back to the full model, and leaves the model alone when it names none", () => {
      const { v } = viewer(m, "lite");
      v.setState({ highlight: ["sartorius_l"] }); // a part of a state: the model stays
      expect(v.variant).toBe("lite");
      v.setState({ variant: "full", mode: "xray", opacity: 0.4 });
      expect(v.variant).toBe("full");
      expect([v.mode, v.opacity]).toEqual(["xray", 0.4]);
    });

    it("shows the solid view of a lighter state that asks for another mode", () => {
      const { v } = viewer(m);
      v.setState({ variant: "lite", mode: "xray" });
      expect([v.variant, v.mode]).toEqual(["lite", "normal"]);
    });
  });

  describe("patches", () => {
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
  const m = meta!;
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

  describe("the debug state", () => {
    it("records the comparison, and rebuilds it with the pose and the highlight", () => {
      const first = viewer(m).v;
      first.setCompare(true);
      first.setPose({ clip: "turn", time: 1.5 });
      first.setHighlight([cellOf(m, "sartorius_l")]);
      const state = JSON.parse(first.stateText()) as DebugState;
      expect([state.compare, state.variant, state.mode]).toEqual([true, "full", "normal"]);

      const { v: second, figures } = viewer(m, "lite");
      second.setState(state);
      expect([second.compare, second.variant]).toEqual([true, "full"]);
      expect(figures.full.scene.visible && figures.lite.scene.visible).toBe(true);
      expect(same(figures, "spine_01")).toBeLessThan(1e-3);
      expect(JSON.parse(second.stateText())).toEqual(state);
    });

    it("ends the comparison where a state names one model, and leaves it alone where it names none", () => {
      const { v } = viewer(m);
      v.setCompare(true);
      v.setState({ highlight: ["sartorius_l"] }); // a part of a state: the display stays
      expect(v.compare).toBe(true);
      v.setState({ variant: "lite" }); // a state from before the comparison
      expect([v.compare, v.variant]).toEqual([false, "lite"]);
      v.setState({ compare: true });
      expect([v.compare, v.variant]).toEqual([true, "full"]);
      v.setState({ compare: false });
      expect([v.compare, v.variant]).toEqual([false, "full"]);
    });

    it("shows the solid view of a state that asks for another mode, as the comparison does", () => {
      const { v } = viewer(m);
      v.setState({ compare: true, mode: "xray" });
      expect([v.compare, v.mode]).toEqual([true, "normal"]);
    });
  });
});

// ---- motion files and holds of the own pose, placed on the surfaces the pipeline rests the figure with

const built = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
const examples: MotionFile | null = meta?.files.motion ? built(`../../dist/${meta.files.motion}`) : null;
const surfaces: Record<string, Skin> | null = (() => {
  const [held, floor] = [built("../../build/verify/holds.json"), built("../../build/verify/motion.json")];
  return held && floor ? { ...floor.surfaces, ...held.surfaces } : null;
})();

describe.skipIf(!meta || !examples || !surfaces)("motion files and holds", () => {
  const m = meta!;
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });
  const FILE: MotionFile = {
    poses: {
      stand: { angles: { root: { rotation: 30 } } }, // replaces the example
      low: { base: "squat_bottom", angles: { spine: { flexion: 3 } } },
      boxed: { setup: "step", hold: { heel: { prop: "top" }, ball: { prop: "top" } }, reach: ["thigh"] },
    },
    clips: {
      sink: {
        loop: true,
        keys: [
          { time: 0, pose: "squat_stand" },
          { time: 1, pose: "low" },
        ],
      },
    },
    setups: { step: { props: [{ id: "top", kind: "box", at: [0, 0.1, 0], size: [1, 0.2, 1] }] } },
  };
  const text = JSON.stringify(FILE);
  const world = (v: Viewer) => v.rig.world(v.rig.solve(v.angles!), v.rootTranslation);
  const at = (v: Viewer, anchor: string) => v.placer.at(v.placer.anchors.get(anchor)!, world(v));
  const metres = (a: THREE.Vector3, b: THREE.Vector3) => a.distanceTo(b);

  it("shows the poses and clips of a file opened beside the examples, each by a key that names the file", async () => {
    const { v, figures } = posed();
    v.openFile(text, "mine.json");
    expect(v.opened!.name).toBe("mine.json");
    const mine = ["file/stand", "file/low", "file/boxed"];
    expect(Object.keys(v.poses)).toEqual(Object.keys(m.poses).concat(mine));
    expect(v.poses["file/stand"]).toBe(v.opened!.poses.stand);
    expect(v.poses.stand).toBe(m.poses.stand); // the example's name stays the example's
    expect(v.origins.map((o) => [o.id, o.name, o.poses])).toEqual([
      ["file", "mine.json", mine],
      ["examples", "", Object.keys(m.poses)],
    ]);
    expect(Object.keys(v.clips)).toEqual(["file/sink", ...m.clips.map((c) => c.name)]);
    expect([...figures.full.clips.keys(), ...figures.lite.clips.keys()]).not.toContain("file/sink"); // placed when played
    expect(v.pose).toBe("stand"); // the example shown stays
    v.selectPose("file/stand");
    expect(figures.full.root.quaternion.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.4);
    await v.selectClip("file/sink");
    expect(v.opened!.loaded("sink")).toBe(true);
    v.scrub(1);
    expect(v.time).toBe(1);
    expect(figures.lite.clips.get("file/sink")!.duration).toBe(1); // on both models
    expect(bone(figures.full, "shin_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(1.5);
    v.selectPose("file/boxed");
    expect(v.setup).toBe("step");
    v.closeFile(); // the pose shown is gone with the file
    expect([v.opened, v.pose, v.setup]).toEqual([null, "stand", null]);
    expect(Object.keys(v.poses)).toEqual(Object.keys(m.poses));
    expect(figures.full.clips.has("file/sink")).toBe(false);
  });

  it("keeps what it shows where a file cannot be opened, and says why", () => {
    const { v } = posed();
    v.selectPose("plank");
    expect(() => v.openFile("{poses: 1}", "a.json")).toThrow(/not JSON/);
    expect(() => v.openFile('{"poses": {"a": {"angels": {}}}}', "a.json")).toThrow(/poses\/a: unknown entry 'angels'/);
    expect(() => v.openFile('{"poses": {"a": {"base": "b"}}}', "a.json")).toThrow(/pose a: base 'b' does not exist/);
    expect([v.opened, v.pose]).toEqual([null, "plank"]);
  });

  it("saves the own pose into the file, in the place of the file's pose it was taken from, else as a new one", () => {
    const { v } = posed();
    v.openFile(text, "mine.json");
    v.selectPose("file/low");
    v.setTab("joints");
    v.setAngle("spine_02", "flexion", 9);
    const first = v.saveFile();
    expect(first.name).toBe("mine.json");
    const saved = JSON.parse(first.text) as MotionFile;
    expect(Object.keys(saved.poses!)).toEqual(Object.keys(FILE.poses!));
    expect(saved.poses!.low.angles!.spine_02.flexion).toBe(9);
    expect(saved.poses!.low.reach).toEqual(["thigh"]);
    expect(saved.poses!.low.hold).toEqual({ heel: { prop: "floor" }, ball: { prop: "floor" } });
    expect(saved.clips).toEqual(FILE.clips);
    expect(v.opened!.file).toEqual(saved); // open with the pose in it
    expect(v.angles).not.toBeNull(); // still editing
    v.setAngle("spine_02", "flexion", 12);
    expect(Object.keys(JSON.parse(v.saveFile().text).poses)).toEqual(Object.keys(FILE.poses!)); // replaced again
    v.selectPose("plank"); // an example: saved as a pose of its own
    v.setTab("anatomy");
    v.setTab("joints");
    const third = JSON.parse(v.saveFile().text) as MotionFile;
    expect(third.poses!.my_pose.hold).toEqual({ flat_palm: { prop: "floor" }, ball: { prop: "floor" } });
  });

  it("saves an own pose without a file as a file of its own", () => {
    const { v } = posed();
    v.setAngles({ upper_arm_r: { flexion: 40 } });
    const { name, text: saved } = v.saveFile();
    expect(name).toBe("my-poses.json");
    expect(JSON.parse(saved)).toEqual({ poses: { my_pose: { angles: { upper_arm_r: { flexion: 40 } } } } });
    expect(v.opened!.name).toBe("my-poses.json");
  });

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

  it("saves the arms that reach as upper_arm, and a state rebuilds them", () => {
    const { v } = posed();
    v.selectPose("pike");
    v.setTab("joints");
    v.setAngle("forearm_l", "flexion", (v.angles!.forearm_l?.flexion ?? 0) + 2);
    expect(JSON.parse(v.saveFile().text).poses.my_pose.reach).toEqual(["upper_arm"]);
    v.setReach("upper_arm_l", false);
    expect(JSON.parse(v.saveFile().text).poses.my_pose.reach).toEqual(["upper_arm_r"]);
    v.setReach("upper_arm_l", true);
    const state = v.state();
    expect(state.reach).toEqual(["upper_arm_r", "upper_arm_l"]);
    const other = posed().v;
    other.setState(state);
    expect(other.reach).toEqual(["upper_arm_r", "upper_arm_l"]);
    const palm = at(other, "flat_palm_l");
    other.setAngle("forearm_l", "flexion", (other.angles!.forearm_l?.flexion ?? 0) + 2);
    expect(metres(at(other, "flat_palm_l"), palm)).toBeLessThan(1e-4);
  });

  it("offers the floor, a pin where there is a point and the props of the setup, a box by its nearest face", () => {
    const { v } = posed();
    v.openFile(text, "mine.json");
    v.selectPose("file/boxed");
    v.setTab("joints");
    expect(v.holdChoices("palm_r")).toEqual(["floor", "pin", "top"]);
    expect(v.holdChoices("back")).toEqual(["floor", "top"]); // a region rests on a plane only
    expect(v.heldOn("heel_r")).toBe("top");
    v.setHold("flat_palm_r", "pin");
    const pin = v.holds!.find((h) => h.anchor.name === "flat_palm_r")!.target;
    expect([pin.kind, pin.prop]).toEqual(["point", undefined]);
    v.setHold("knee_l", "top");
    const face = v.holds!.find((h) => h.anchor.name === "knee_l")!.target;
    expect([face.kind, face.prop, face.direction!.toArray()]).toEqual(["plane", "top", [0, 1, 0]]);
    expect(() => v.setHold("back", "pin")).toThrow(/back cannot be held on pin/);
  });

  it("records the file, the holds and the legs that reach, and a state rebuilds them", () => {
    const { v } = posed();
    v.openFile(text, "mine.json");
    v.selectPose("file/low");
    v.setTab("joints");
    v.setAngle("spine_02", "flexion", 9);
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.file).toEqual({ name: "mine.json", motion: FILE });
    expect(state.useFrom).toEqual({ kind: "pose", name: "file/low" });
    expect(state.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(Object.keys(state.hold!)).toEqual(["heel_r", "heel_l", "ball_r", "ball_l"]);

    const other = posed().v;
    other.setState(state);
    expect(other.opened!.file).toEqual(FILE);
    expect(other.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(JSON.parse(other.stateText())).toEqual(state);
    const feet = ["heel_r", "ball_l"].map((a) => at(other, a));
    other.setAngle("shin_r", "flexion", other.angles!.shin_r.flexion + 4); // the legs keep reaching
    ["heel_r", "ball_l"].forEach((a, k) => expect(metres(at(other, a), feet[k]), a).toBeLessThan(1e-4));
    other.setState({ pose: "plank" }); // a part of a state: the file stays open
    expect(other.opened).not.toBeNull();
  });
});

// ---- clips made in the viewer, from own poses as keys

// each clip is played anew after every change: under load these take seconds
describe.skipIf(!meta || !examples || !surfaces)("clips made in the viewer", { timeout: 30000 }, () => {
  const m = meta!;
  const setups = () => new Map(Object.keys(m.setups).map((name) => [name, new THREE.Group()]));
  const posed = () => viewer(m, "full", setups(), { motion: examples!, surface: (name) => surfaces![name] });
  const FEET = ["heel_r", "heel_l", "ball_r", "ball_l"];
  const anchorAt = (v: Viewer, anchor: string, q: THREE.Quaternion[], root: Vec3) =>
    v.placer.at(v.placer.anchors.get(anchor)!, v.rig.world(q, root));
  const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));

  // A squat made from own poses: standing with the knees a little bent, held on the floor with the legs reaching; the
  // examples' half squat passed on the way down and up, as their squat passes it to stay over the feet; the bottom with
  // the arms raised and the feet pinned, held there; standing again. (Knees that reach within a degree of straight are
  // DESIGN §26's known limit.)
  function squat(v: Viewer) {
    v.makeClip("squat");
    v.goToKey(1); // the examples' half squat as the own pose
    v.makeClip();
    v.addKey(0.8);
    v.selectPose("squat_stand");
    v.setTab("joints");
    v.setAngle("shin_r", "flexion", 6);
    v.setAngle("shin_l", "flexion", 6);
    v.setTab("moves");
    v.addKey(0);
    v.selectPose("squat_bottom");
    v.setTab("joints");
    v.setAngle("upper_arm_r", "flexion", 100);
    v.setAngle("upper_arm_l", "flexion", 100);
    for (const anchor of FEET) v.setHold(anchor, "pin");
    v.setTab("moves");
    v.addKey(1.6);
    v.setKeyPass(1, true);
    v.goToKey(2);
    v.addKey(2.2); // unchanged: the same pose
    v.goToKey(0);
    v.addKey(3.2);
    v.goToKey(1);
    v.addKey(2.7);
    v.setKeyPass(4, true);
    v.setClipLoop(true);
  }

  it("makes a clip of own poses as keys, with their holds, pins and legs that reach, and plays it", () => {
    const { v, figures } = posed();
    squat(v);
    const made = v.making!;
    expect(made.name).toBe("my_clip");
    expect(made.clip.keys.map((k) => [k.time, k.pose, !!k.pass])).toEqual([
      [0, "my_clip_2", false],
      [0.8, "my_clip_1", true],
      [1.6, "my_clip_3", false],
      [2.2, "my_clip_3", false],
      [2.7, "my_clip_1", true],
      [3.2, "my_clip_2", false],
    ]);
    const floor = { heel: { prop: "floor" }, ball: { prop: "floor" } };
    const pins = { heel: { pin: true }, ball: { pin: true } };
    expect(made.clip.keys.map((k) => k.hold)).toEqual([floor, floor, pins, pins, floor, floor]);
    expect(made.clip.keys.every((k) => JSON.stringify(k.reach) === '["thigh"]')).toBe(true);
    expect(Object.keys(made.poses).sort()).toEqual(["my_clip_1", "my_clip_2", "my_clip_3"]);
    expect(made.poses.my_clip_3.angles!.upper_arm_r.flexion).toBe(100);
    expect(made.clip.loop).toBe(true);

    expect(v.madeProblem).toBe("");
    const clip = v.made!;
    expect([clip.name, clip.duration, clip.loop, clip.frames.times.length]).toEqual(["my_clip", 3.2, true, 97]);
    expect([v.madeKey, Object.keys(v.clips)[0]]).toEqual(["making/my_clip", "making/my_clip"]);
    expect(v.clips["making/my_clip"]).toBe(clip);
    expect(figures.lite.clips.get("making/my_clip")!.duration).toBeCloseTo(3.2, 6); // on both models
    // the feet stay where they stand in every frame
    const { rotations, rootTranslation } = clip.frames;
    for (const anchor of ["ball_r", "ball_l"]) {
      const first = anchorAt(v, anchor, rotations[0], rootTranslation[0]);
      const off = Math.max(...rotations.map((q, f) => anchorAt(v, anchor, q, rootTranslation[f]).distanceTo(first)));
      expect(off, anchor).toBeLessThan(1e-3);
    }
    v.selectClip("making/my_clip");
    v.scrub(1.6);
    expect(bone(figures.full, "shin_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(1.5);
    // the frame shown, taken over as a key with the hold the clip has then
    v.scrub(1.3);
    v.addKey(1.3);
    expect(v.making!.clip.keys[2]).toEqual({
      time: 1.3,
      pose: "my_clip_4",
      hold: { heel: { prop: "floor" }, ball: { prop: "floor" } },
      reach: ["thigh"],
    });
  });

  // A pike push-up made from own poses: the pike with both arms reaching, the elbows bent a little, the pike again.
  function pike(v: Viewer) {
    v.selectPose("pike");
    v.makeClip();
    v.addKey(0);
    v.setTab("joints");
    for (const side of ["_r", "_l"])
      v.setAngle("forearm" + side, "flexion", (v.angles!["forearm" + side]?.flexion ?? 0) + 2);
    v.setTab("moves");
    v.addKey(1.2);
    v.goToKey(0);
    v.addKey(2.4);
    v.setClipLoop(true);
  }

  it("switches the limbs that reach of a key, open where the clip holds their places there", () => {
    const { v } = posed();
    pike(v);
    expect(v.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm"], ["upper_arm"], ["upper_arm"]]);
    expect(v.madeProblem).toBe("");
    v.goToKey(1);
    expect([0, 1, 2].map((k) => v.keyReach(k))).toEqual(Array(3).fill(["upper_arm_r", "upper_arm_l"]));
    // the arms' hands are held (one anchor each), the legs' heels are not
    expect(["upper_arm_r", "upper_arm_l", "thigh_r", "thigh_l"].map((joint) => v.canKeyReach(1, joint))).toEqual([
      true,
      true,
      false,
      false,
    ]);
    v.setKeyReach(1, "thigh_r", true); // refused
    expect(v.making!.clip.keys[1].reach).toEqual(["upper_arm"]);

    v.setKeyReach(1, "upper_arm_r", false); // this key's right arm lets go; the key after keeps its arms
    expect(v.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm"], ["upper_arm_l"], ["upper_arm"]]);
    expect(v.keyReach(1)).toEqual(["upper_arm_l"]);
    expect(v.reach).toEqual(["upper_arm_l"]); // the key's own pose follows
    expect(v.madeProblem).toBe("");
    const palm = (f: number) => {
      const { rotations, rootTranslation } = v.made!.frames;
      return anchorAt(v, "flat_palm_l", rotations[f], rootTranslation[f]);
    };
    expect(palm(36).distanceTo(palm(0))).toBeLessThan(1e-3); // the left hand stays on its pin through the key
    v.setKeyReach(1, "upper_arm_l", false);
    expect(v.making!.clip.keys[1].reach).toEqual([]);
    v.setKeyReach(1, "upper_arm_l", true);
    v.setKeyReach(1, "upper_arm_r", true);
    expect(v.making!.clip.keys[1].reach).toEqual(["upper_arm"]);
  });

  it("keeps the key after as it was where it wrote no reach of its own", () => {
    const { v } = posed();
    const file = {
      poses: { pressed: { base: "pike", angles: { forearm: { flexion: 2 } } } },
      clips: {
        press: {
          keys: [
            { time: 0, pose: "pike" },
            { time: 1, pose: "pressed" },
            { time: 2, pose: "pike" },
          ],
        },
      },
    };
    v.openFile(JSON.stringify(file), "press.json");
    v.makeClip("file/press"); // its keys take their poses' reach
    v.goToKey(0);
    expect(v.keyReach(0)).toEqual(["upper_arm_r", "upper_arm_l"]);
    v.setKeyReach(0, "upper_arm_r", false);
    // the first key's reach applies from there on: the key after is written as it was, the one after that follows it
    expect(v.making!.clip.keys.map((k) => k.reach)).toEqual([["upper_arm_l"], ["upper_arm"], undefined]);
    expect(v.madeProblem).toBe("");
    expect(v.keyReach(2)).toEqual(["upper_arm_r", "upper_arm_l"]);
  });

  it("goes to a key: its pose as the own pose, kept by its holds where the clip has them, and puts it back", () => {
    const { v } = posed();
    squat(v);
    v.goToKey(2);
    expect(v.key).toBe(2);
    expect(v.angles!.upper_arm_r.flexion).toBe(100);
    expect(v.holds!.map((h) => [h.anchor.name, h.target.kind, h.target.prop])).toEqual(
      FEET.map((anchor) => [anchor, "point", undefined]),
    );
    expect(v.reach).toEqual(["thigh_r", "thigh_l"]);
    // the key stops on a frame: the own pose is that frame
    const frame = Math.round(1.6 * 30);
    const shown = v.rig.solve(v.angles!);
    const [q, root] = [v.made!.frames.rotations[frame], v.made!.frames.rootTranslation[frame]];
    expect(Math.max(...v.rig.joints.map((j) => degrees(shown[j.index], q[j.index])))).toBeLessThan(0.02);
    expect(Math.hypot(...v.rootTranslation.map((x, i) => x - root[i]))).toBeLessThan(1e-3);

    const feet = FEET.map((anchor) => anchorAt(v, anchor, shown, v.rootTranslation));
    v.setTab("joints");
    v.setAngle("upper_arm_r", "flexion", 60);
    v.putBack();
    expect(v.making!.poses.my_clip_3.angles!.upper_arm_r.flexion).toBe(60); // both keys that name it
    expect(v.making!.clip.keys[2].hold).toEqual({ heel: { pin: true }, ball: { pin: true } });
    const after = v.rig.solve(v.making!.poses.my_clip_3.angles!);
    expect(degrees(after[v.rig.index.get("upper_arm_r")!], shown[v.rig.index.get("upper_arm_r")!])).toBeGreaterThan(30);
    // the feet stayed on their pins, and the clip has them there
    const now = v.made!.frames;
    FEET.forEach((anchor, i) =>
      expect(anchorAt(v, anchor, now.rotations[frame], now.rootTranslation[frame]).distanceTo(feet[i])).toBeLessThan(
        1e-3,
      ),
    );
    // a pose of the examples is never changed: the key gets a pose made for it
    v.makeClip("squat");
    v.goToKey(2);
    v.setAngle("spine_02", "flexion", 12);
    v.putBack();
    expect(v.making!.clip.keys[2].pose).toBe("squat_1");
    expect(v.making!.clip.keys[3].pose).toBe("squat_bottom");
  });

  it("changes a key's time, moves and removes keys, and says why a clip cannot be played", () => {
    const { v } = posed();
    squat(v);
    v.goToKey(3);
    v.setKeyTime(3, 2.5);
    expect(v.making!.clip.keys.map((k) => k.time)).toEqual([0, 0.8, 1.6, 2.5, 2.7, 3.2]);
    v.setKeyTime(3, 1.6); // another key is there
    expect(v.making!.clip.keys[3].time).toBe(2.5);
    v.setKeyTime(1, 2.8); // past two others: in its place in time
    expect(v.making!.clip.keys.map((k) => [k.time, k.pose])).toEqual([
      [0, "my_clip_2"],
      [1.6, "my_clip_3"],
      [2.5, "my_clip_3"],
      [2.7, "my_clip_1"],
      [2.8, "my_clip_1"],
      [3.2, "my_clip_2"],
    ]);
    expect(v.key).toBe(2); // the chosen key followed
    v.moveKey(2, -1);
    expect([v.making!.clip.keys[1].time, v.key]).toEqual([1.6, 1]);
    v.removeKey(0);
    expect(v.made).toBeNull();
    expect(v.madeProblem).toMatch(/the keys begin at 0 s/);
    expect(v.savable).toBe(false);
    expect(Object.keys(v.clips)).not.toContain("making/my_clip");

    v.makeClip();
    v.setAngles({ upper_arm_r: { flexion: 40 } });
    v.addKey(0);
    v.selectPose("plank");
    v.addKey(1);
    expect(v.madeProblem).toMatch(/a clip with holds needs one from its first key on/);
  });

  it("puts the clip and its poses on a setup, and the first key on the equipment on stage", () => {
    const { v } = posed();
    v.selectPose("chin_up_hang");
    v.makeClip();
    v.addKey(0);
    expect([v.making!.clip.setup, v.making!.poses.my_clip_1.setup]).toEqual(["pullup_bar", "pullup_bar"]);
    expect(v.making!.clip.keys[0].hold).toEqual({ palm: { prop: "bar" } });
    v.addKey(1);
    expect(v.made!.setup).toBe("pullup_bar");
    v.setClipSetup(null);
    expect([v.making!.clip.setup, v.making!.poses.my_clip_1.setup]).toEqual([undefined, undefined]);
    expect(v.madeProblem).toMatch(/no prop bar/);
    expect(v.setup).toBeNull();
    expect(v.holds).toBeNull(); // the own pose let go of the bar, which is gone
  });

  it("saves the clip and its poses into the file, which opens again with the same clip", async () => {
    const { v } = posed();
    squat(v);
    const saved = v.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    const file = JSON.parse(saved.text) as MotionFile;
    expect(Object.keys(file.poses!)).toEqual(Object.keys(v.making!.poses));
    expect(file.clips!.my_clip).toEqual(v.making!.clip);
    expect(v.opened!.name).toBe("my_clip.motion.json");
    expect(v.opened!.clips[0].frames.rootTranslation).toEqual(v.made!.frames.rootTranslation);
    expect(v.making).not.toBeNull(); // still making it
    await expect(saved.text).toMatchFileSnapshot("../../tests/data/viewer-clip.motion.json");

    const other = posed().v;
    other.openFile(saved.text, saved.name);
    const again = other.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.made!.frames.rotations);
    expect(again.holds).toEqual(v.made!.holds);
    // an own pose is not saved while a clip is made, and a file of its own takes the clip's name
    v.goToKey(1);
    v.setAngle("spine_02", "flexion", 5);
    expect(Object.keys(JSON.parse(v.saveFile().text).poses)).toEqual(Object.keys(file.poses!));
  });

  it("saves a clip whose arms reach, one key with the right arm let go, which opens again with the same clip", async () => {
    const { v } = posed();
    pike(v);
    v.goToKey(1);
    v.setKeyReach(1, "upper_arm_r", false);
    const saved = v.saveFile();
    expect(saved.name).toBe("my_clip.motion.json");
    expect(JSON.parse(saved.text).clips.my_clip.keys.map((k: { reach: string[] }) => k.reach)).toEqual([
      ["upper_arm"],
      ["upper_arm_l"],
      ["upper_arm"],
    ]);
    await expect(saved.text).toMatchFileSnapshot("../../tests/data/viewer-arms.motion.json");
    const other = posed().v;
    other.openFile(saved.text, saved.name);
    const again = other.opened!.clips.find((c) => c.name === "my_clip")!;
    expect(again.frames.rotations).toEqual(v.made!.frames.rotations);
    expect(again.holds).toEqual(v.made!.holds);
    expect(again.frames.reach).toEqual(v.made!.frames.reach);
  });

  it("goes on with a clip of the file or the examples, shown on as made, and back to the file's when it ends", async () => {
    const { v, figures } = posed();
    v.makeClip("squat");
    expect(v.making!.clip).toBe(examples!.clips!.squat);
    expect(v.clips["making/squat"]).toBe(v.made);
    expect(v.clips.squat).toBe(m.clips.find((c) => c.name === "squat")); // the example stays in its list
    expect(v.made!.holds).toEqual(m.clips.find((c) => c.name === "squat")!.holds);
    const sink = {
      poses: { low: { base: "squat_bottom", angles: { spine: { flexion: 3 } } } },
      clips: {
        sink: {
          keys: [
            { time: 0, pose: "squat_stand" },
            { time: 1, pose: "low" },
          ],
        },
      },
    };
    v.openFile(JSON.stringify(sink), "mine.json");
    await v.selectClip("file/sink");
    v.makeClip("file/sink");
    expect(v.clip).toBe("making/sink"); // shown on, as made
    expect(v.origins[0].clips).toEqual([]); // the file's gives way in its list: saving replaces it
    v.setKeyTime(1, 1.5);
    expect(v.clips["making/sink"].duration).toBe(1.5);
    expect(figures.full.clips.get("making/sink")!.duration).toBeCloseTo(1.5, 6);
    v.endClip();
    expect([v.making, v.made, v.key]).toEqual([null, null, null]);
    expect(Object.keys(v.clips)).toEqual(["file/sink", ...m.clips.map((c) => c.name)]);
    expect(figures.full.clips.get("file/sink")!.duration).toBeCloseTo(1, 6); // the file's as it was
    expect(v.clip).toBe("file/sink");
  });

  it("makes a new clip's poses its own, and keeps the name of another clip of the file", () => {
    const { v } = posed();
    squat(v);
    v.saveFile();
    v.goToKey(0);
    v.makeClip(); // the pose of my_clip's key is not this clip's
    v.addKey(0);
    expect(v.making!.name).toBe("my_clip_2");
    expect(v.making!.clip.keys[0].pose).toBe("my_clip_2_1");
    expect(Object.keys(v.making!.poses)).toEqual(["my_clip_2_1"]);
    v.renameClip("my_clip"); // the file's other clip
    v.renameClip("Not a name");
    expect(v.making!.name).toBe("my_clip_2");
    v.renameClip("stretch");
    expect(v.making!.name).toBe("stretch");
  });

  it("records the clip being made, and a state rebuilds it", () => {
    const { v } = posed();
    squat(v);
    v.goToKey(2);
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.making).toEqual({ ...v.making, key: 2 });

    const other = posed().v;
    other.setState(state);
    expect(other.making).toEqual(v.making);
    expect(other.key).toBe(2);
    expect(other.made!.frames.rootTranslation).toEqual(v.made!.frames.rootTranslation);
    expect(JSON.parse(other.stateText())).toEqual(state);
    other.setState({ ...state, making: null, clip: null, pose: "stand" });
    expect(other.making).toBeNull();
  });
});

const bone = (figure: Model, name: string) => figure.boneByName.get(name)!.quaternion;

// ---- the own pose's start, and the library: motion files shown beside the examples

describe.skipIf(!meta || !examples || !surfaces)("starting points and the library", { timeout: 30000 }, () => {
  const m = meta!;
  const SHELF: MotionFile = {
    poses: {
      reach_up: { base: "stand", angles: { upper_arm: { flexion: 150 } } },
      stand: { angles: { root: { rotation: 30 } } }, // an example's name: the example stays
      boxed: { setup: "crate", hold: { heel: { prop: "top" }, ball: { prop: "top" } }, reach: ["thigh"] },
    },
    clips: {
      reach: {
        loop: true,
        keys: [
          { time: 0, pose: "stand" },
          { time: 1, pose: "reach_up" },
        ],
      },
    },
    setups: { crate: { props: [{ id: "top", kind: "box", at: [0, 0.1, 0], size: [1, 0.2, 1] }] } },
  };
  const library = [
    { name: "shelf.json", text: JSON.stringify(SHELF) },
    { name: "broken.json", text: "{poses" },
  ];
  const posed = () => viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name] });
  const shelved = () =>
    viewer(m, "full", new Map(), { motion: examples!, surface: (name) => surfaces![name], library });

  it("takes a pose over as the own pose to edit, with its holds, from any tab", () => {
    const { v } = shelved();
    v.startFrom("plank");
    expect(v.tab).toBe("anatomy");
    expect([v.pose, v.useFrom]).toEqual([null, { kind: "pose", name: "plank" }]);
    expect(v.holds!.map((h) => h.anchor.name)).toEqual(["flat_palm_r", "flat_palm_l", "ball_r", "ball_l"]);
    v.setTab("joints");
    v.startFrom("squat_stand"); // the legs that reach come along
    expect(v.reach).toEqual(["thigh_r", "thigh_l"]);
    expect(v.edited).toBe(false); // its start, for Reset pose
  });

  const REACH = "library/shelf.json/reach";
  const BOXED = "library/shelf.json/boxed";
  const MINE = { poses: { stand: { angles: { root: { rotation: -40 } } } } }; // an example's and the library's name

  it("lists every pose and clip of a library file by a key that names the file, and one that cannot be shown", async () => {
    const { v, figures } = shelved();
    expect(v.origins).toEqual([
      {
        id: "library/shelf.json",
        name: "shelf.json",
        problem: "",
        poses: ["reach_up", "stand", "boxed"].map((pose) => "library/shelf.json/" + pose),
        clips: [REACH],
        hung: [],
      },
      {
        id: "library/broken.json",
        name: "broken.json",
        problem: expect.stringMatching(/^not JSON/),
        poses: [],
        clips: [],
        hung: [],
      },
      {
        id: "examples",
        name: "",
        problem: "",
        poses: Object.keys(m.poses),
        clips: m.clips.map((c) => c.name),
        hung: [],
      },
    ]);
    expect(v.poses.stand).toBe(m.poses.stand);
    expect(Object.keys(v.clips)).toEqual([REACH, ...m.clips.map((c) => c.name)]);
    expect(v.clips[REACH]).toMatchObject({ name: "reach", duration: 1, loop: true });
    expect(figures.full.clips.has(REACH) || figures.lite.clips.has(REACH)).toBe(false); // placed when played
    expect(v.setupNames).toEqual([...Object.keys(m.setups), "crate"]);
    v.selectPose(BOXED);
    expect(v.setup).toBe("crate");
    await v.selectClip(REACH);
    expect(figures.full.clips.has(REACH) && figures.lite.clips.has(REACH)).toBe(true);
    v.scrub(1);
    expect(bone(figures.full, "upper_arm_r").angleTo(new THREE.Quaternion())).toBeGreaterThan(2);
    // the open file's list comes first; a name in it and in the library stays in both
    v.openFile(JSON.stringify({ poses: { boxed: { angles: { spine: { flexion: 10 } } } } }), "mine.json");
    expect(v.origins.map((o) => o.poses.filter((key) => key.endsWith("/boxed")))).toEqual([
      ["file/boxed"],
      [BOXED],
      [],
      [],
    ]);
    expect(v.poses["file/boxed"]).toBe(v.opened!.poses.boxed);
    expect(v.poses[BOXED].setup).toBe("crate");
  });

  it("shows the pose chosen where an example, a library file and the open file have its name, and saves that one", () => {
    const { v, figures } = shelved();
    v.openFile(JSON.stringify(MINE), "mine.json");
    const stands = v.origins.map((o) => o.poses.filter((key) => nameOf(key) === "stand"));
    expect(stands).toEqual([["file/stand"], ["library/shelf.json/stand"], [], ["stand"]]);
    const turn = (key: string) => {
      v.selectPose(key);
      expect(v.pose).toBe(key);
      return Math.round(THREE.MathUtils.radToDeg(figures.full.root.quaternion.angleTo(new THREE.Quaternion())));
    };
    expect(["file/stand", "library/shelf.json/stand", "stand"].map(turn)).toEqual([40, 30, 0]);
    // the library's taken over and saved: its angles, as a pose of the open file's own beside the file's stand
    v.setTab("joints");
    v.startFrom("library/shelf.json/stand");
    expect(v.useFrom).toEqual({ kind: "pose", name: "library/shelf.json/stand" });
    let saved = JSON.parse(v.saveFile().text) as MotionFile;
    expect([saved.poses!.stand.angles, saved.poses!.my_pose.angles]).toEqual([
      { root: { rotation: -40 } },
      { root: { rotation: 30 } },
    ]);
    // the file's taken over and saved in its place
    v.startFrom("file/stand");
    v.setAngle("spine_02", "flexion", 5);
    saved = JSON.parse(v.saveFile().text) as MotionFile;
    expect(saved.poses!.stand.angles).toEqual({ root: { rotation: -40 }, spine_02: { flexion: 5 } });
    expect(saved.poses!.my_pose.angles).toEqual({ root: { rotation: 30 } });
  });

  it("makes a clip from the one chosen where the library and the examples have its name, and saves that one", () => {
    const squat = { ...SHELF, clips: { squat: SHELF.clips!.reach } }; // an example's name
    const { v } = viewer(m, "full", new Map(), {
      motion: examples!,
      surface: (name) => surfaces![name],
      library: [{ name: "shelf.json", text: JSON.stringify(squat) }],
    });
    expect(v.origins.map((o) => o.clips.filter((key) => nameOf(key) === "squat"))).toEqual([
      ["library/shelf.json/squat"],
      ["squat"],
    ]);
    v.makeClip("library/shelf.json/squat");
    expect([v.making!.name, v.making!.clip]).toEqual(["squat", SHELF.clips!.reach]);
    expect(JSON.parse(v.saveFile().text).clips.squat).toEqual(SHELF.clips!.reach);
    v.endClip();
    v.closeFile();
    v.makeClip("squat");
    expect(v.making!.clip).toBe(examples!.clips!.squat);
    expect(JSON.parse(v.saveFile().text).clips.squat).toEqual(examples!.clips!.squat);
  });

  it("records where the pose or clip shown comes from, and reads a name alone as before", async () => {
    const { v } = shelved();
    v.selectPose("library/shelf.json/stand");
    expect(v.state().pose).toBe("library/shelf.json/stand");
    const other = shelved().v;
    await other.setState(v.state());
    expect(other.pose).toBe("library/shelf.json/stand");
    // an example the open file has the name of is written as the example's
    v.openFile(JSON.stringify(MINE), "mine.json");
    v.selectPose("stand");
    const state = JSON.parse(v.stateText()) as DebugState;
    expect(state.pose).toBe("examples/stand");
    await other.setState(state);
    expect([other.opened?.name, other.pose]).toEqual(["mine.json", "stand"]);
    expect(JSON.parse(other.stateText())).toEqual(state);
    // a state copied before keys: a name alone is the open file's, else the example's, else the first library file's
    await other.setState({ pose: "stand" });
    expect(other.pose).toBe("file/stand");
    await other.setState({ pose: "reach_up" });
    expect(other.pose).toBe("library/shelf.json/reach_up");
    await other.setState({ clip: { name: "reach", time: 0.5 } });
    expect([other.clip, other.time]).toEqual([REACH, 0.5]);
    await other.setState({ clip: null, pose: "squat_stand" });
    expect(other.pose).toBe("squat_stand");
    other.closeFile();
    await other.setPose({ pose: "stand" });
    expect(other.pose).toBe("stand");
  });

  it("places a library clip's frames when it is first played, and at once when played again", async () => {
    const { v } = shelved();
    const shelf = v.library[0].opened!;
    expect([v.loading, shelf.loaded("reach")]).toEqual([null, false]);
    const played = v.selectClip(REACH);
    expect(v.loading).toMatchObject({ clip: REACH });
    expect(v.clip).toBeNull(); // shown once placed
    await played;
    expect([v.loading, v.clip, v.playing, shelf.loaded("reach")]).toEqual([null, REACH, true, true]);
    v.closeClip();
    const again = v.selectClip(REACH);
    expect([v.loading, v.clip]).toEqual([null, REACH]);
    await again;
  });

  it("drops the placing of a clip's frames for a pick meanwhile", async () => {
    const { v } = shelved();
    const played = v.selectClip(REACH);
    v.selectPose(BOXED);
    await played;
    expect([v.loading, v.clip, v.pose]).toEqual([null, null, BOXED]);
  });

  it("lists a library pose or clip without placing it, and names one that cannot be placed", async () => {
    const hanging: MotionFile = {
      poses: {
        feet_down: {
          base: "chin_up_hang",
          setup: "pullup_bar",
          hold: { palm: { prop: "bar" }, ball: { prop: "floor" } },
          reach: ["upper_arm"],
        },
      },
      clips: {
        down: {
          setup: "pullup_bar",
          keys: [
            { time: 0, pose: "feet_down" },
            { time: 0.1, pose: "feet_down" },
          ],
        },
      },
    };
    const { v } = viewer(m, "full", new Map(), {
      motion: examples!,
      surface: (name) => surfaces![name],
      library: [{ name: "hanging.json", text: JSON.stringify(hanging) }],
    });
    const [pose, clip] = ["library/hanging.json/feet_down", "library/hanging.json/down"];
    expect(v.origins[0]).toMatchObject({ problem: "", poses: [pose], clips: [clip] });
    v.selectPose("plank");
    v.selectPose(pose);
    expect(v.pose).toBe("plank"); // kept
    expect(v.failed.poses[pose]).toMatch(/upper_arm_r cannot reach/);
    await v.selectClip(clip);
    expect([v.clip, v.loading]).toEqual([null, null]);
    expect(v.failed.clips[clip]).toMatch(/frame 0\): upper_arm_r cannot reach/);
  });

  it("takes a library pose over and saves it with the setup it stands on", () => {
    const { v } = shelved();
    v.setTab("joints");
    v.startFrom(BOXED);
    expect(v.reach).toEqual(["thigh_r", "thigh_l"]);
    const saved = JSON.parse(v.saveFile().text) as MotionFile;
    expect(saved.poses!.my_pose).toMatchObject({ setup: "crate", reach: ["thigh"] });
    expect(saved.setups).toEqual({ crate: SHELF.setups!.crate });
  });

  it("goes on with a library clip, its poses taken along, and saves a file that plays it", () => {
    const { v } = shelved();
    v.makeClip(REACH);
    expect(v.making!.clip).toEqual(SHELF.clips!.reach);
    expect(Object.keys(v.making!.poses)).toEqual(["stand", "reach_up"]); // the file's own stand, as it plays them
    const apart = (a: THREE.Quaternion[][], b: THREE.Quaternion[][]) =>
      Math.max(...a.flatMap((frame, f) => frame.map((q, j) => q.angleTo(b[f][j]))));
    expect(apart(v.made!.frames.rotations, v.library[0].opened!.clips[0].frames.rotations)).toBeLessThan(1e-6);
    const saved = v.saveFile();
    const file = JSON.parse(saved.text) as MotionFile;
    expect(file.poses!.reach_up.angles!.upper_arm_r.flexion).toBe(150);
    expect(file.poses!.reach_up.base).toBeUndefined(); // every joint by its own name
    const other = posed().v;
    other.openFile(saved.text, saved.name);
    expect(apart(other.opened!.clips[0].frames.rotations, v.made!.frames.rotations)).toBeLessThan(1e-6);
  });

  it("undoes the making of a clip step by step, and brings back one ended unsaved", () => {
    const { v } = shelved();
    v.setTab("joints");
    v.makeClip();
    v.addKey(0);
    v.setAngle("spine_02", "flexion", 20);
    v.addKey(1);
    expect(v.making!.clip.keys).toHaveLength(2);
    v.endClip();
    expect(v.making).toBeNull();
    expect(v.undo()).toBe(true);
    expect(v.making!.clip.keys).toHaveLength(2);
    v.undo(); // the second key
    expect(v.making!.clip.keys).toHaveLength(1);
    v.undo(); // the bend
    expect(v.angles!.spine_02?.flexion ?? 0).not.toBe(20);
    v.undo(); // the first key
    v.undo(); // the new clip
    expect(v.making).toBeNull();
    v.redo();
    expect(v.making!.clip.keys).toHaveLength(0);
  });

  it("shows a pose the keys step to: an example at once, a library pose once the stepping pauses, only the last", () => {
    vi.useFakeTimers();
    try {
      const { v } = shelved();
      const STAND = "library/shelf.json/stand";
      v.pickPose("plank");
      expect([v.pose, v.placing]).toEqual(["plank", null]);
      v.pickPose(BOXED); // held down: each step takes the place of the one before
      v.pickPose(STAND);
      expect([v.pose, v.placing]).toEqual(["plank", STAND]);
      vi.advanceTimersByTime(200);
      expect([v.pose, v.placing, v.setup]).toEqual([STAND, null, null]); // BOXED, on its crate, was never placed
      v.pickPose(BOXED);
      vi.advanceTimersByTime(200);
      v.pickPose(STAND); // placed before: at once
      expect([v.pose, v.placing]).toEqual([STAND, null]);
      v.pickPose("library/shelf.json/reach_up");
      v.selectPose("plank"); // any other pick drops the pose that waits
      vi.advanceTimersByTime(200);
      expect([v.pose, v.placing]).toEqual(["plank", null]);
    } finally {
      vi.useRealTimers();
    }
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

  it("undoes and redoes edits of the own pose, a slider's run of steps as one", () => {
    const { v } = viewer(m);
    v.setTab("joints");
    const start = v.angles;
    const elbow = start!.forearm_r?.flexion;
    expect(v.undo()).toBe(false);
    v.setAngle("upper_arm_r", "flexion", 10);
    v.setAngle("upper_arm_r", "flexion", 20); // the same slider at once: one step
    v.setAngle("forearm_r", "flexion", 30);
    expect(v.angles!.forearm_r.flexion).toBe(30);
    expect(v.undo()).toBe(true);
    expect([v.angles!.upper_arm_r.flexion, v.angles!.forearm_r?.flexion]).toEqual([20, elbow]);
    expect(v.undo()).toBe(true);
    expect(v.angles).toBe(start);
    expect(v.undo()).toBe(false);
    expect(v.redo()).toBe(true);
    expect(v.angles!.upper_arm_r.flexion).toBe(20);
    v.setAngle("spine_02", "flexion", 5); // an edit drops what could be redone
    expect(v.redo()).toBe(false);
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
