import { ABOUT, type DebugState, formatState, tidyAngles } from "../debug";
import type { Making } from "../engine/making";
import type { Variant } from "../engine/meta";
import type { View } from "../engine/view";
import * as look from "../look";
import type { Viewer } from "../state.svelte";
import type { Figure } from "./figure.svelte";

// What the debug state reads and sets of the Viewer: its figure and clip maker, and the view chosen.
type Uses = Pick<
  Viewer,
  | "figure"
  | "maker"
  | "canvas"
  | "compare"
  | "compareBodies"
  | "modes"
  | "mode"
  | "opacity"
  | "theme"
  | "scene"
  | "layers"
  | "head"
  | "highlight"
  | "hidden"
  | "stretchShown"
  | "deepShown"
  | "useShown"
  | "useGiven"
  | "otherSide"
  | "roles"
  | "playing"
  | "marks"
  | "setVariant"
  | "setCompare"
  | "setCompareBodies"
  | "setLayers"
  | "setHead"
  | "setMode"
  | "setHighlight"
  | "setHidden"
  | "setDeepShown"
  | "setRoles"
  | "setOtherSide"
>;

/** What the Viewer does for the debug state, beside showing the pose or clip, which its figure does. */
export interface DebugHooks {
  /** The camera, its view as the shots name it, and `state.dirty` for a redraw. */
  view: Pick<View, "camera" | "shotView" | "setCamera" | "state">;
  /** Nothing to undo or redo from here on. */
  clearHistory(): void;
  /** One model, or both side by side. */
  show(variant: Variant, compare: boolean): void;
  /** The theme on the page and on the stage, and the scene options. */
  applyLook(): void;
  /** The shading stays as the state has it, whether the graphics card keeps up or not. */
  keepShading(): void;
}

/** The debug state (debug.ts): the view as the Debug tab copies it, and the view rebuilt from one. */
export class DebugStates {
  #viewer: Uses;
  #hooks: DebugHooks;

  constructor(viewer: Uses, hooks: DebugHooks) {
    this.#viewer = viewer;
    this.#hooks = hooks;
  }

  // the figure of the body shown now
  get #figure(): Figure {
    return this.#viewer.figure;
  }

  /** The view as the Debug tab copies it and `hmr.state` gives it. */
  state(): DebugState {
    const { meta, own, placer } = this.#figure;
    const idsOf = (cells: ReadonlySet<number>) => meta.structures.filter((s) => cells.has(s.cell)).map((s) => s.id);
    return {
      about: ABOUT,
      model: { name: meta.name, version: meta.version, file: this.#figure.file },
      variant: this.#figure.variant,
      compare: this.#viewer.compare,
      ...(this.#viewer.compareBodies && { compareBodies: true }),
      viewport: [this.#viewer.canvas.clientWidth, this.#viewer.canvas.clientHeight],
      camera: this.#hooks.view.camera(),
      view: this.#hooks.view.shotView(),
      mode: this.#viewer.mode,
      opacity: this.#viewer.opacity,
      theme: look.resolveTheme(this.#viewer.theme),
      scene: { ...this.#viewer.scene },
      layers: { ...this.#viewer.layers },
      ...(this.#figure.meta.face && { head: this.#figure.head }),
      highlight: idsOf(this.#viewer.highlight),
      ...(this.#viewer.hidden.size && { hidden: idsOf(this.#viewer.hidden) }),
      stretched: this.#viewer.stretchShown,
      use: this.#viewer.useShown,
      ...(this.#viewer.useGiven && { given: true }),
      ...(this.#viewer.deepShown && { deep: true }),
      otherSide: this.#viewer.otherSide,
      roles: this.#viewer.roles,
      pose: this.#figure.pose && this.#figure.motion.refOf("pose", this.#figure.pose),
      clip: this.#figure.clip
        ? { name: this.#figure.motion.refOf("clip", this.#figure.clip), time: this.#figure.time }
        : null,
      setup: this.#figure.setup,
      ...(own.angles && own.holds?.length && { hold: placer.describe(own.holds) }),
      ...(own.angles && own.reach.length && { reach: own.reach }),
      ...(own.angles && {
        useFrom: this.#figure.useFrom && {
          ...this.#figure.useFrom,
          name: this.#figure.motion.refOf(this.#figure.useFrom.kind, this.#figure.useFrom.name),
        },
      }),
      angles: tidyAngles(own.angles ?? this.#figure.currentAngles()),
      rootTranslation: own.angles ? own.rootTranslation : this.#figure.currentPose().rootTranslation,
      marks: this.#viewer.marks,
      ...(this.#figure.opened && { file: { name: this.#figure.opened.name, motion: this.#figure.opened.file } }),
      ...(this.#viewer.maker.making && { making: { ...this.#viewer.maker.making, key: this.#viewer.maker.key } }),
    };
  }

  stateText(): string {
    return formatState(this.state());
  }

  /**
   * Rebuild a state copied from the debug tab; missing parts stay as they are. Resolves once shown: a clip of the
   * library or the open file first has its frames placed.
   */
  setState(s: Partial<DebugState>): Promise<void> {
    this.#hooks.clearHistory(); // a view rebuilt starts a history of its own
    if (s.compare || s.compareBodies === false) void this.#viewer.setCompareBodies(false); // one comparison at a time
    const file = s.file;
    if (
      file &&
      (file.name !== this.#figure.opened?.name ||
        JSON.stringify(file.motion) !== JSON.stringify(this.#figure.opened?.file))
    ) {
      this.#figure.motion.openFile(JSON.stringify(file.motion), file.name); // first: the pose or clip shown may be the file's
    }
    if (s.making !== undefined) {
      // before the clip or own pose shown, which may be the one being made
      const { key = null, ...making } = s.making ?? {};
      this.#viewer.maker.rebuild(s.making ? (making as Making) : null, key);
    }
    if (s.compare && this.#figure.hasLite) this.#hooks.show("full", true);
    else if (s.variant && this.#figure.files[s.variant]) this.#viewer.setVariant(s.variant);
    else if (s.compare === false && this.#viewer.compare) this.#viewer.setCompare(false);
    if (s.layers) this.#viewer.setLayers(s.layers);
    if (s.head) this.#viewer.setHead(s.head, false);
    if (s.mode && this.#viewer.modes.includes(s.mode)) this.#viewer.setMode(s.mode, s.opacity ?? this.#viewer.opacity);
    const cells = (ids: string[]) => ids.map((id) => this.#figure.cellOf.get(id)).filter((cell) => cell !== undefined);
    if (s.highlight) this.#viewer.setHighlight(cells(s.highlight));
    // a whole state names what is hidden where something is
    if (s.hidden || (s.about !== undefined && this.#viewer.hidden.size)) this.#viewer.setHidden(cells(s.hidden ?? []));
    if (s.deep !== undefined || s.about !== undefined) this.#viewer.setDeepShown(!!s.deep); // a whole state names it where it is on
    if (s.roles) this.#viewer.setRoles(s.roles);
    if (s.stretched !== undefined) this.#viewer.stretchShown = s.stretched;
    if (s.use !== undefined) this.#viewer.useShown = s.use;
    if (s.given !== undefined || s.about !== undefined) this.#viewer.useGiven = !!s.given; // a whole state names it where it is on
    const clip = s.clip ? this.#figure.motion.keyOf("clip", s.clip.name) : null; // once the file and the clip being made are there
    const shown = this.#figure.whenPlaced(clip, () => this.#setRest(s, clip));
    // the other body beside this one once this one shows the view, which it takes then
    return s.compareBodies ? shown.then(() => this.#viewer.setCompareBodies(true)) : shown;
  }

  // The part of a state from the pose or clip shown on, once a clip's frames are placed.
  #setRest(s: Partial<DebugState>, clip: string | null) {
    if (s.clip || s.pose) this.#viewer.playing = false;
    // the side goes with what a state shows: one that does not record it shows the side written
    if (s.otherSide !== undefined || s.clip || s.pose || s.angles) this.#viewer.setOtherSide(!!s.otherSide);
    this.#figure.showNamed(s, clip);
    if (s.camera) this.#hooks.view.setCamera(s.camera);
    const { theme, ...scene } = look.stateLook(s); // shown, not remembered
    if (theme) this.#viewer.theme = theme;
    Object.assign(this.#viewer.scene, scene);
    if (scene.shading) this.#hooks.keepShading();
    this.#hooks.applyLook();
    if (s.marks) this.#viewer.marks = s.marks;
    this.#figure.restretch();
    this.#figure.repaint();
    this.#hooks.view.state.dirty = true;
  }
}
