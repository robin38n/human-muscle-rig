import * as THREE from "three";
import type { Lang, Meta, Mode, ViewSpec } from "./engine/meta";
import * as model from "./engine/model";
import { createPaletteTexture, paintPalette } from "./engine/palette";
import { createView, type View } from "./engine/view";
import { paintedCells, surfaceCells, toggleCells } from "./selection";

const MODES: Mode[] = ["normal", "xray", "isolate"];

export interface PoseRequest {
  clip?: string | null;
  time?: number | null;
  pose?: string | null;
}

/**
 * App state and the actions on it. The UI reads the state; actions apply to the figure at once,
 * so a `render()` right after an action shows it.
 */
export class Viewer {
  mode = $state<Mode>("normal");
  opacity = $state(0.22);
  highlight = $state.raw<ReadonlySet<number>>(new Set());
  layers = $state<Record<string, boolean>>({});
  clip = $state<string | null>(null);
  time = $state(0);
  playing = $state(false);
  pose = $state<string | null>(null);
  lang = $state<Lang>("en");
  uiVisible = $state(true);

  readonly meta: Meta;
  #figure: model.Model;
  #view: View;
  #palette: THREE.DataTexture;
  #veilPalette: THREE.DataTexture;
  #surfaceOf: Map<number, number[]>;

  /** Load metadata and model from `base`; ?glb=<file name> in the page URL picks another GLB from there. */
  static async load(canvas: HTMLCanvasElement, base: string): Promise<Viewer> {
    const res = await fetch(`${base}human-muscle-rig.json`);
    if (!res.ok) throw new Error(`metadata not found (${res.status})`);
    const meta: Meta = await res.json();
    const palette = createPaletteTexture(meta.palette);
    const veilPalette = createPaletteTexture(meta.palette); // x-ray veil: same colours, never cut out
    const requested = new URLSearchParams(location.search).get("glb");
    const file = requested && /^[\w.-]+\.glb$/.test(requested) ? requested : meta.files.glbMeshopt;
    const figure = await model.loadModel(base + file, meta, palette, veilPalette);
    const scene = new THREE.Scene();
    scene.add(figure.scene);
    return new Viewer(meta, figure, createView(canvas, scene), palette, veilPalette);
  }

  constructor(meta: Meta, figure: model.Model, view: View, palette: THREE.DataTexture, veilPalette: THREE.DataTexture) {
    this.meta = meta;
    this.#figure = figure;
    this.#view = view;
    this.#palette = palette;
    this.#veilPalette = veilPalette;
    this.#surfaceOf = surfaceCells(meta);
    this.layers = Object.fromEntries(meta.layers.map((l) => [l.id, true]));
    this.setMode("normal");
    this.#applyPose(null, 0, meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
  }

  setMode(mode: Mode, opacity = this.opacity) {
    if (!MODES.includes(mode)) throw new Error(`unknown mode ${mode}`);
    this.mode = mode;
    this.opacity = opacity;
    model.setMode(this.#figure, mode, opacity);
    this.#repaint();
  }

  setHighlight(cells: Iterable<number>) {
    this.highlight = new Set(cells);
    this.#repaint();
  }

  toggleHighlight(cells: number[]) {
    this.setHighlight(toggleCells(this.highlight, cells));
  }

  setLayers(flags: Record<string, boolean>) {
    model.setLayerVisibility(this.#figure, flags);
    for (const [id, on] of Object.entries(flags)) if (id in this.layers) this.layers[id] = !!on;
    this.#view.state.dirty = true;
  }

  selectClip(clip: string | null) {
    this.playing = clip !== null;
    this.#applyPose(clip, 0);
  }

  selectPose(pose: string) {
    this.playing = false;
    this.#applyPose(null, 0, pose);
  }

  togglePlay() {
    this.playing = !this.playing;
  }

  scrub(time: number) {
    this.playing = false;
    this.#applyPose(this.clip, time);
  }

  /** A clip at a time, a static pose by name, or the rest pose when neither is given. */
  setPose({ clip = null, time = 0, pose = null }: PoseRequest) {
    this.playing = false;
    this.#applyPose(clip, time ?? 0, pose);
  }

  setView(spec: ViewSpec) {
    this.#view.setView(spec);
  }

  render() {
    this.#view.render();
  }

  skinnedPositions(layer: string, indices?: number[] | null) {
    return model.skinnedPositions(this.#figure, layer, indices);
  }

  /** Frame loop: advances a playing clip and draws only when something changed. */
  start() {
    let last = performance.now();
    const frame = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      if (this.playing && this.clip) {
        const duration = this.#figure.clips.get(this.clip)!.duration;
        this.#applyPose(this.clip, (this.time + dt) % duration);
      }
      if (this.#view.state.dirty) this.#view.render();
      requestAnimationFrame(frame);
    };
    frame(last);
  }

  #applyPose(clip: string | null, time: number, pose: string | null = null) {
    if (pose && !this.meta.poses[pose]) throw new Error(`unknown pose ${pose}`);
    this.clip = clip;
    this.time = time;
    this.pose = clip ? null : pose;
    model.setPose(this.#figure, clip, time, this.pose ? this.meta.poses[this.pose] : null);
    this.#view.state.dirty = true;
  }

  #repaint() {
    const highlight = paintedCells(this.highlight, this.mode, this.#surfaceOf);
    paintPalette(this.#palette, this.meta, { highlight, solidOnly: this.mode !== "normal" });
    paintPalette(this.#veilPalette, this.meta, { highlight });
    this.#view.state.dirty = true;
  }
}
