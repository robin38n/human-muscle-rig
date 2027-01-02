import { restPosition } from "../engine/model";
import { type Picker, surfaceAt } from "../engine/pick";
import type { View } from "../engine/view";
import { patchPick } from "../selection";
import type { Viewer } from "../state.svelte";
import type { PaneUse } from "./layout";

const NAME_DELAY_SECONDS = 0.09;
const NAME_AGAIN_SECONDS = 0.12;

interface Place {
  x: number;
  y: number;
}

type Uses = Pick<
  Viewer,
  | "figure"
  | "beside"
  | "canvas"
  | "paneUses"
  | "mode"
  | "xrayPick"
  | "tab"
  | "drawn"
  | "marking"
  | "marks"
  | "highlight"
  | "toggleHighlight"
  | "comeTo"
>;

export interface PointingHooks {
  view: Pick<View, "paneAt" | "pixel" | "ray" | "state">;
  drawOnly(use: PaneUse | null, pick?: boolean): void;
}

export class Pointing {
  pointed = $state.raw<(Place & { cell: number }) | null>(null);
  asked = $state.raw<(Place & { cells: number[]; name?: string; from?: HTMLElement }) | null>(null);
  #over: (Place & { since: number; asked: number | null }) | null = null;
  #asking = false;
  #picked: number[] = [];
  #viewer: Uses;
  #hooks: PointingHooks;

  constructor(viewer: Uses, hooks: PointingHooks) {
    this.#viewer = viewer;
    this.#hooks = hooks;
  }

  click(clientX: number, clientY: number, twice: boolean) {
    const viewer = this.#viewer;
    const pane = this.#hooks.view.paneAt(clientX, clientY);
    const use = viewer.paneUses[pane] ?? viewer.paneUses[0];
    if (!(viewer.marking && viewer.tab === "debug")) {
      if (twice) return viewer.comeTo(this.#picked);
      this.#picked = this.#pickedBy(this.#cellAt(use, pane, clientX, clientY));
      if (this.#picked.length) viewer.toggleHighlight(this.#picked);
      return;
    }
    if (use.figure === "other") return;
    const figure = viewer.figure.models[use.variant]!;
    const alpha = viewer.figure.palette.image.data as Uint8Array;
    const hit = surfaceAt(figure, viewer.figure.meta, this.#hooks.view.ray(clientX, clientY, pane), alpha);
    if (hit) {
      const { cell, layer, point, vertex } = hit;
      const rest = restPosition(figure, layer, vertex);
      viewer.marks = [...viewer.marks, { structure: viewer.figure.cellName(cell), layer, point, vertex, rest }];
      this.#hooks.view.state.dirty = true;
    }
  }

  ask(at: Place | null) {
    const { canvas, highlight } = this.#viewer;
    const { left, top, width, height } = canvas.getBoundingClientRect();
    this.pointed = null;
    if (at) this.asked = { cells: this.#structureAt(at), ...at };
    else {
      const middle = { x: left + width / 2, y: top + height / 2 };
      this.asked = { cells: [...highlight].slice(-1), ...middle, from: canvas };
    }
  }

  chosen(): number[] {
    const { highlight } = this.#viewer;
    return highlight.size || !this.#over ? [...highlight] : this.#structureAt(this.#over);
  }

  hover(at: Place | null) {
    this.#over = at && { ...at, since: performance.now() / 1000, asked: null };
    if (!at) this.pointed = null;
    else if (this.pointed) this.pointed = { ...this.pointed, ...at };
  }

  nameUnder(now: number) {
    const over = this.#over;
    const { drawn, paneUses } = this.#viewer;
    if (!over || this.#asking || (over.asked !== null && drawn === over.asked)) return;
    if (now - over.since < (over.asked !== null ? NAME_AGAIN_SECONDS : this.pointed ? 0 : NAME_DELAY_SECONDS)) return;
    [this.#asking, over.asked, over.since] = [true, drawn, now];
    const pane = this.#hooks.view.paneAt(over.x, over.y);
    const answer = this.cellSoon(paneUses[pane] ?? paneUses[0], pane, over.x, over.y);
    void answer
      .catch(() => null)
      .then((cell) => {
        this.#asking = false;
        const named = cell === null ? null : this.#viewer.figure.named(cell);
        if (this.#over) this.pointed = named && { cell: named.cell, x: this.#over.x, y: this.#over.y };
      });
  }

  async cellSoon(use: PaneUse, pane: number, clientX: number, clientY: number): Promise<number | null> {
    return (await this.#look(use, pane, clientX, clientY, (picker, at) => picker.cellSoon(...at))) ?? null;
  }

  #cellAt(use: PaneUse, pane: number, clientX: number, clientY: number): number | null {
    return this.#look(use, pane, clientX, clientY, (picker, at) => picker.cell(...at)) ?? null;
  }

  #structureAt({ x, y }: Place): number[] {
    const { paneUses, figure } = this.#viewer;
    const pane = this.#hooks.view.paneAt(x, y);
    const cell = this.#cellAt(paneUses[pane] ?? paneUses[0], pane, x, y);
    const named = cell === null ? null : figure.named(cell);
    return named ? [named.cell] : [];
  }

  #pickedBy(cell: number | null): number[] {
    if (cell === null) return [];
    const { figure, highlight } = this.#viewer;
    const patch = figure.patchOf.get(cell);
    if (patch) return patchPick(patch, figure.cellOf, highlight);
    return figure.structureOf.has(cell) ? [cell] : [];
  }

  #look<T>(
    use: PaneUse,
    pane: number,
    clientX: number,
    clientY: number,
    look: (picker: Picker, at: Parameters<Picker["cell"]>) => T,
  ): T | undefined {
    const { beside, mode, xrayPick } = this.#viewer;
    const figure = use.figure === "this" ? this.#viewer.figure : beside;
    if (!figure) return undefined;
    const { view, drawOnly } = this.#hooks;
    const { x, y, width, height } = view.pixel(clientX, clientY, pane);
    const through = mode === "xray" && xrayPick;
    drawOnly(use, true);
    try {
      return look(figure.pickers[use.variant]!, [view.state.camera, x, y, width, height, through]);
    } finally {
      drawOnly(null);
    }
  }
}
