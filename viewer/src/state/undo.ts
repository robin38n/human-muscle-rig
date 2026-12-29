import type { Making } from "../engine/making";
import type { Centre } from "../engine/mass";
import type { Mode } from "../engine/meta";
import type { Angles } from "../engine/rig";
import type { OwnSnapshot } from "./own.svelte";

/** What an edit of the own pose or the clip being made changes, as undo gives it back. */
export interface Snapshot extends OwnSnapshot {
  setup: string | null;
  making: Making | null;
  key: number | null;
  keyPose: { pose: string; angles: Angles } | null;
  from: string | null;
}

/**
 * What is drawn of the figure. A step that changes it leaves every pose as it is, and keeps only what it changes, so that
 * what was chosen since stays as it is undone.
 */
export interface Drawn {
  highlight: ReadonlySet<number>;
  hidden: ReadonlySet<number>;
  mode: Mode;
  opacity: number;
  layers: Record<string, boolean>;
  useShown: boolean;
  useGiven: boolean;
  stretchShown: boolean;
  deepShown: boolean;
  otherSide: boolean;
  centre: Centre;
}

/** What the Viewer does for the history: it says how things stand, and puts them back. */
interface Kept {
  snapshot(): Snapshot;
  /** How what a step keeps of what is drawn stands now. */
  drawn(step: Partial<Drawn>): Partial<Drawn>;
  restore(step: Step): void;
}

type Step = Snapshot | Partial<Drawn>;

const EDIT_RUN = 1000; // ms within which edits of one kind (a slider's steps) make one step of undo

/**
 * Undo and redo of the edits of the own pose and the clip being made, and of what is drawn of the figure, by snapshots
 * the Viewer takes and restores.
 */
export class History {
  #past: Step[] = []; // how things stood before each step, the last last (undo)
  #future: Step[] = []; // and after each step undone (redo)
  #lastEdit = { kind: null as string | null, at: 0 }; // a run of one kind of edit is one step (a slider dragged)
  #viewer: Kept;

  constructor(viewer: Kept) {
    this.#viewer = viewer;
  }

  /**
   * Undo the last step: the own pose as it was (with its holds and limbs that reach), the clip being made and its chosen
   * key, or what was drawn. A run of one kind of edit (a slider dragged, its steps by key) is one step. False where there
   * is nothing to undo.
   */
  undo(): boolean {
    return this.#go(this.#past, this.#future);
  }

  /** Redo the last step undone; false where there is none. */
  redo(): boolean {
    return this.#go(this.#future, this.#past);
  }

  /** Keep what an edit is about to change, for undo; an edit of the kind and soon after the last one is the same step. */
  record(kind: string | null = null) {
    const now = performance.now();
    const same = kind !== null && kind === this.#lastEdit.kind && now - this.#lastEdit.at < EDIT_RUN;
    this.#lastEdit = { kind, at: now };
    if (!same) this.#keep(this.#viewer.snapshot());
  }

  /** Keep what is about to change of what is drawn. */
  recordDrawn(was: Partial<Drawn>) {
    this.#lastEdit = { kind: null, at: 0 };
    this.#keep(was);
  }

  /** Nothing to undo or redo: a view rebuilt starts a history of its own. */
  clear() {
    [this.#past, this.#future] = [[], []];
    this.#lastEdit = { kind: null, at: 0 };
  }

  #keep(step: Step) {
    this.#past.push(step);
    if (this.#past.length > 200) this.#past.shift();
    this.#future = [];
  }

  // The last step of one list given back, what it changes kept in the other.
  #go(from: Step[], to: Step[]): boolean {
    const step = from.pop();
    if (!step) return false;
    to.push("making" in step ? this.#viewer.snapshot() : this.#viewer.drawn(step));
    this.#lastEdit = { kind: null, at: 0 };
    this.#viewer.restore(step);
    return true;
  }
}
