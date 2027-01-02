import { ABOUT, type DebugState, formatState, tidyAngles } from "../debug";
import type { Making } from "../engine/making";
import type { Variant } from "../engine/meta";
import type { View } from "../engine/view";
import * as look from "../look";
import type { Viewer } from "../state.svelte";
import type { Figure } from "./figure.svelte";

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

export interface DebugHooks {
  view: Pick<View, "camera" | "shotView" | "setCamera" | "state">;
  clearHistory(): void;
  show(variant: Variant, compare: boolean): Promise<void>;
  applyLook(): void;
  keepShading(): void;
}

export class DebugStates {
  #viewer: Uses;
  #hooks: DebugHooks;

  constructor(viewer: Uses, hooks: DebugHooks) {
    this.#viewer = viewer;
    this.#hooks = hooks;
  }

  get #figure(): Figure {
    return this.#viewer.figure;
  }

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

  setState(s: Partial<DebugState>): Promise<void> {
    this.#hooks.clearHistory();
    if (s.compare || s.compareBodies === false) void this.#viewer.setCompareBodies(false);
    const file = s.file;
    if (
      file &&
      (file.name !== this.#figure.opened?.name ||
        JSON.stringify(file.motion) !== JSON.stringify(this.#figure.opened?.file))
    ) {
      this.#figure.motion.openFile(JSON.stringify(file.motion), file.name);
    }
    if (s.making !== undefined) {
      const { key = null, ...making } = s.making ?? {};
      this.#viewer.maker.rebuild(s.making ? (making as Making) : null, key);
    }
    const comes: Promise<void>[] = [];
    if (s.compare && this.#figure.hasLite) comes.push(this.#hooks.show("full", true));
    else if (s.variant && this.#figure.files[s.variant]) comes.push(this.#viewer.setVariant(s.variant));
    else if (s.compare === false && this.#viewer.compare) comes.push(this.#viewer.setCompare(false));
    if (s.layers) this.#viewer.setLayers(s.layers);
    if (s.head) comes.push(this.#viewer.setHead(s.head, false));
    if (s.mode && this.#viewer.modes.includes(s.mode)) this.#viewer.setMode(s.mode, s.opacity ?? this.#viewer.opacity);
    const cells = (ids: string[]) => ids.map((id) => this.#figure.cellOf.get(id)).filter((cell) => cell !== undefined);
    if (s.highlight) this.#viewer.setHighlight(cells(s.highlight));
    if (s.hidden || (s.about !== undefined && this.#viewer.hidden.size)) this.#viewer.setHidden(cells(s.hidden ?? []));
    if (s.deep !== undefined || s.about !== undefined) this.#viewer.setDeepShown(!!s.deep);
    if (s.roles) this.#viewer.setRoles(s.roles);
    if (s.stretched !== undefined) this.#viewer.stretchShown = s.stretched;
    if (s.use !== undefined) this.#viewer.useShown = s.use;
    if (s.given !== undefined || s.about !== undefined) this.#viewer.useGiven = !!s.given;
    const clip = s.clip ? this.#figure.motion.keyOf("clip", s.clip.name) : null;
    comes.push(this.#figure.whenPlaced(clip, () => this.#setRest(s, clip)));
    const shown = Promise.all(comes).then(() => {});
    return s.compareBodies ? shown.then(() => this.#viewer.setCompareBodies(true)) : shown;
  }

  #setRest(s: Partial<DebugState>, clip: string | null) {
    if (s.clip || s.pose) this.#viewer.playing = false;
    if (s.otherSide !== undefined || s.clip || s.pose || s.angles) this.#viewer.setOtherSide(!!s.otherSide);
    this.#figure.showNamed(s, clip);
    if (s.camera) this.#hooks.view.setCamera(s.camera);
    const { theme, ...scene } = look.stateLook(s);
    if (theme) this.#viewer.theme = theme;
    Object.assign(this.#viewer.scene, scene);
    if (scene.shading) this.#hooks.keepShading();
    this.#hooks.applyLook();
    if (s.marks)
      this.#viewer.marks = s.marks.filter(
        (mark) => Array.isArray(mark?.point) && mark.point.length === 3 && mark.point.every(Number.isFinite),
      );
    this.#figure.restretch();
    this.#figure.repaint();
    this.#hooks.view.state.dirty = true;
  }
}
