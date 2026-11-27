import type { Held, Leg } from "../engine/holds";
import type { Making } from "../engine/making";
import type { Vec3 } from "../engine/meta";
import type { Angles } from "../engine/rig";
import type { Viewer } from "../state.svelte";

/** What an edit of the own pose or the clip being made changes, as undo gives it back. */
export interface Snapshot {
  angles: Angles | null;
  rootTranslation: Vec3;
  holds: Held[] | null;
  reach: string[];
  base: Viewer["base"];
  setup: string | null;
  fixed: Held[];
  legs: Leg[];
  origin: string | null;
  making: Making | null;
  key: number | null;
  keyPose: { pose: string; angles: Angles } | null;
  from: string | null;
}

const EDIT_RUN = 1000; // ms within which edits of one kind (a slider's steps) make one step of undo

/** Undo and redo of the edits of the own pose and the clip being made, by snapshots the figure's side takes and restores. */
export class History {
  #past: Snapshot[] = []; // the own pose and the clip being made before each edit, the last last (undo)
  #future: Snapshot[] = []; // and after each edit undone (redo)
  #lastEdit = { kind: null as string | null, at: 0 }; // a run of one kind of edit is one step (a slider dragged)
  #side: { snapshot(): Snapshot; restore(s: Snapshot): void };

  constructor(side: { snapshot(): Snapshot; restore(s: Snapshot): void }) {
    this.#side = side;
  }

  /**
   * Undo the last edit of the own pose or the clip being made: the own pose as it was (with its holds and limbs that
   * reach), the clip being made and its chosen key. A run of one kind of edit (a slider dragged, its steps by key) is
   * one step. False where there is nothing to undo.
   */
  undo(): boolean {
    const was = this.#past.pop();
    if (!was) return false;
    this.#future.push(this.#side.snapshot());
    this.#restore(was);
    return true;
  }

  /** Redo the last edit undone; false where there is none. */
  redo(): boolean {
    const next = this.#future.pop();
    if (!next) return false;
    this.#past.push(this.#side.snapshot());
    this.#restore(next);
    return true;
  }

  /** Keep what an edit is about to change, for undo; an edit of the kind and soon after the last one is the same step. */
  record(kind: string | null = null) {
    const now = performance.now();
    const same = kind !== null && kind === this.#lastEdit.kind && now - this.#lastEdit.at < EDIT_RUN;
    this.#lastEdit = { kind, at: now };
    if (same) return;
    this.#past.push(this.#side.snapshot());
    if (this.#past.length > 200) this.#past.shift();
    this.#future = [];
  }

  /** Nothing to undo or redo: a view rebuilt starts a history of its own. */
  clear() {
    [this.#past, this.#future] = [[], []];
  }

  #restore(s: Snapshot) {
    this.#lastEdit = { kind: null, at: 0 };
    this.#side.restore(s);
  }
}
