import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DebugState } from "./debug";
import type { Meta, Variant } from "./engine/meta";
import type { Model } from "./engine/model";
import { createPaletteTexture } from "./engine/palette";
import type { Picker } from "./engine/pick";
import { ROLE_COLORS } from "./engine/roles";
import type { View } from "./engine/view";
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
  const fake = () => ({ visible: true, skeleton: { update() {} } });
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

function viewer(meta: Meta, start: Variant = "full") {
  const view = {
    state: { dirty: false, camera: new THREE.PerspectiveCamera() },
    controls: { enabled: true },
    camera: () => ({ type: "perspective", position: [0, 1, 5], target: [0, 1, 0], fov: 35 }),
    shotView: () => ({ azimuth: 0, elevation: 0, center: [0, 1, 0], height: 2 }),
    pixel: () => ({ x: 0, y: 0, width: 1, height: 1 }),
    project: (points: unknown[]) => points.map(() => [0, 0]),
    render() {},
    resize() {},
    setLook() {},
    setCamera() {},
  } as unknown as View;
  let hit: number | null = null;
  const picker = (): Picker => ({ sync: vi.fn(), cell: () => hit });
  const palette = createPaletteTexture(meta.palette);
  const veilPalette = createPaletteTexture(meta.palette);
  const figures = { full: figure(meta, ["muscles", "bones"]), lite: figure(meta, ["body"]) };
  const v = new Viewer({
    meta,
    files: { full: "full.glb", lite: "lite.glb" },
    canvas: { clientWidth: 100, clientHeight: 100 } as HTMLCanvasElement,
    figures,
    setups: new Map(),
    view,
    palette,
    veilPalette,
    pickers: { full: picker(), lite: picker() },
    start,
  });
  return { v, figures, palette, veilPalette, click: (cell: number | null) => ((hit = cell), v.click(0, 0)) };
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
