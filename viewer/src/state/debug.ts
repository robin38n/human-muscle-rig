import { ABOUT, type DebugState, formatState, tidyAngles } from "../debug";
import type { Held } from "../engine/holds";
import type { Making } from "../engine/making";
import * as look from "../look";
import type { Viewer } from "../state.svelte";
import type { Side } from "./side";

// What the debug state reads and sets of the Viewer, and what it calls on the figure's side.
type Uses = Pick<
  Viewer,
  | "meta"
  | "file"
  | "canvas"
  | "variant"
  | "compare"
  | "compareBodies"
  | "hasLite"
  | "modes"
  | "mode"
  | "opacity"
  | "theme"
  | "scene"
  | "layers"
  | "highlight"
  | "stretchShown"
  | "useShown"
  | "useFrom"
  | "roles"
  | "pose"
  | "clip"
  | "time"
  | "playing"
  | "setup"
  | "angles"
  | "rootTranslation"
  | "holds"
  | "reach"
  | "base"
  | "placer"
  | "marks"
  | "opened"
  | "making"
  | "key"
  | "openFile"
  | "setVariant"
  | "setCompare"
  | "setCompareBodies"
  | "setLayers"
  | "setMode"
  | "setHighlight"
  | "setRoles"
>;
type Calls = Pick<
  Side,
  | "view"
  | "clearHistory"
  | "keyOf"
  | "refOf"
  | "rebuildMaking"
  | "show"
  | "hasModel"
  | "whenPlaced"
  | "applyPose"
  | "currentAngles"
  | "currentPose"
  | "setOrigin"
  | "applyCustom"
  | "keepHolds"
  | "showSetup"
  | "applyLook"
  | "restretch"
  | "repaint"
>;

/** The debug state (debug.ts): the view as the Debug tab copies it, and the view rebuilt from one. */
export class DebugStates {
  #viewer: Uses;
  #side: Calls;

  constructor(viewer: Uses, side: Calls) {
    this.#viewer = viewer;
    this.#side = side;
  }

  /** The view as the Debug tab copies it and `hmr.state` gives it. */
  state(): DebugState {
    const ids = this.#viewer.meta.structures.filter((s) => this.#viewer.highlight.has(s.cell)).map((s) => s.id);
    return {
      about: ABOUT,
      model: { name: this.#viewer.meta.name, version: this.#viewer.meta.version, file: this.#viewer.file },
      variant: this.#viewer.variant,
      compare: this.#viewer.compare,
      ...(this.#viewer.compareBodies && { compareBodies: true }),
      viewport: [this.#viewer.canvas.clientWidth, this.#viewer.canvas.clientHeight],
      camera: this.#side.view.camera(),
      view: this.#side.view.shotView(),
      mode: this.#viewer.mode,
      opacity: this.#viewer.opacity,
      theme: look.resolveTheme(this.#viewer.theme),
      scene: { ...this.#viewer.scene },
      layers: { ...this.#viewer.layers },
      highlight: ids,
      stretched: this.#viewer.stretchShown,
      use: this.#viewer.useShown,
      roles: this.#viewer.roles,
      pose: this.#viewer.pose && this.#side.refOf("pose", this.#viewer.pose),
      clip: this.#viewer.clip ? { name: this.#side.refOf("clip", this.#viewer.clip), time: this.#viewer.time } : null,
      setup: this.#viewer.setup,
      ...(this.#viewer.angles &&
        this.#viewer.holds?.length && { hold: this.#viewer.placer.describe(this.#viewer.holds) }),
      ...(this.#viewer.angles && this.#viewer.reach.length && { reach: this.#viewer.reach }),
      ...(this.#viewer.angles && {
        useFrom: this.#viewer.useFrom && {
          ...this.#viewer.useFrom,
          name: this.#side.refOf(this.#viewer.useFrom.kind, this.#viewer.useFrom.name),
        },
      }),
      angles: tidyAngles(this.#viewer.angles ?? this.#side.currentAngles()),
      rootTranslation: this.#viewer.angles ? this.#viewer.rootTranslation : this.#side.currentPose().rootTranslation,
      marks: this.#viewer.marks,
      ...(this.#viewer.opened && { file: { name: this.#viewer.opened.name, motion: this.#viewer.opened.file } }),
      ...(this.#viewer.making && { making: { ...this.#viewer.making, key: this.#viewer.key } }),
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
    this.#side.clearHistory(); // a view rebuilt starts a history of its own
    if (s.compare || s.compareBodies === false) void this.#viewer.setCompareBodies(false); // one comparison at a time
    const file = s.file;
    if (
      file &&
      (file.name !== this.#viewer.opened?.name ||
        JSON.stringify(file.motion) !== JSON.stringify(this.#viewer.opened?.file))
    ) {
      this.#viewer.openFile(JSON.stringify(file.motion), file.name); // first: the pose or clip shown may be the file's
    }
    if (s.making !== undefined) {
      // before the clip or own pose shown, which may be the one being made
      const { key = null, ...making } = s.making ?? {};
      this.#side.rebuildMaking(s.making ? (making as Making) : null, key);
    }
    if (s.compare && this.#viewer.hasLite)
      this.#side.show("full", true, !!s.camera); // the camera it records is set below
    else if (s.variant && this.#side.hasModel(s.variant)) this.#viewer.setVariant(s.variant);
    else if (s.compare === false && this.#viewer.compare) this.#viewer.setCompare(false);
    if (s.layers) this.#viewer.setLayers(s.layers);
    if (s.mode && this.#viewer.modes.includes(s.mode)) this.#viewer.setMode(s.mode, s.opacity ?? this.#viewer.opacity);
    if (s.highlight) {
      const cellOf = new Map(this.#viewer.meta.structures.map((x) => [x.id, x.cell]));
      this.#viewer.setHighlight(s.highlight.map((id) => cellOf.get(id)).filter((c) => c !== undefined));
    }
    if (s.roles) this.#viewer.setRoles(s.roles);
    if (s.stretched !== undefined) this.#viewer.stretchShown = s.stretched;
    if (s.use !== undefined) this.#viewer.useShown = s.use;
    const clip = s.clip ? this.#side.keyOf("clip", s.clip.name) : null; // once the file and the clip being made are there
    const shown = this.#side.whenPlaced(clip, () => this.#setRest(s, clip));
    // the other body beside this one once this one shows the view, which it takes then
    return s.compareBodies ? shown.then(() => this.#viewer.setCompareBodies(true)) : shown;
  }

  // The part of a state from the pose or clip shown on, once a clip's frames are placed.
  #setRest(s: Partial<DebugState>, clip: string | null) {
    if (s.clip || s.pose) this.#viewer.playing = false;
    if (s.clip) this.#side.applyPose(clip, s.clip.time);
    else if (s.pose) this.#side.applyPose(null, 0, this.#side.keyOf("pose", s.pose));
    else if (s.angles) {
      // the pose or clip the own pose was taken over from
      this.#viewer.useFrom = s.useFrom
        ? { ...s.useFrom, name: this.#side.keyOf(s.useFrom.kind, s.useFrom.name) }
        : null;
      const held = s.hold ? (this.#viewer.placer.targets(s.hold).filter((h) => h.target !== "pin") as Held[]) : [];
      this.#viewer.holds = held.length ? held : null;
      this.#viewer.reach = this.#viewer.holds ? (s.reach ?? []) : [];
      this.#side.setOrigin(null);
      this.#side.applyCustom(s.angles, s.rootTranslation ?? [0, 0, 0]);
      this.#side.keepHolds();
      this.#viewer.base = {
        angles: s.angles,
        rootTranslation: this.#viewer.rootTranslation,
        holds: this.#viewer.holds,
        reach: this.#viewer.reach,
      };
      if (s.setup !== undefined) this.#side.showSetup(s.setup); // an own pose keeps the equipment it was made on
    }
    if (s.camera) this.#side.view.setCamera(s.camera);
    const { theme, ...scene } = look.stateLook(s); // shown, not remembered
    if (theme) this.#viewer.theme = theme;
    Object.assign(this.#viewer.scene, scene);
    this.#side.applyLook();
    if (s.marks) this.#viewer.marks = s.marks;
    this.#side.restretch();
    this.#side.repaint();
    this.#side.view.state.dirty = true;
  }
}
