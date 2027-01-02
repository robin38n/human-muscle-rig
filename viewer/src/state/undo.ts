import type { Making } from "../engine/making";
import type { Centre } from "../engine/mass";
import type { Mode } from "../engine/meta";
import type { Angles } from "../engine/rig";
import type { OwnSnapshot } from "./own.svelte";

export interface Snapshot extends OwnSnapshot {
  setup: string | null;
  clip: string | null;
  time: number;
  pose: string | null;
  making: Making | null;
  key: number | null;
  keyPose: { pose: string; angles: Angles } | null;
  from: string | null;
}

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

interface Kept {
  snapshot(): Snapshot;
  drawn(step: Partial<Drawn>): Partial<Drawn>;
  restore(step: Step): void;
}

type Step = Snapshot | Partial<Drawn>;

const EDIT_RUN = 1000;

export class History {
  #past: Step[] = [];
  #future: Step[] = [];
  #lastEdit = { kind: null as string | null, at: 0 };
  #viewer: Kept;

  constructor(viewer: Kept) {
    this.#viewer = viewer;
  }

  undo(): boolean {
    return this.#go(this.#past, this.#future);
  }

  redo(): boolean {
    return this.#go(this.#future, this.#past);
  }

  record(kind: string | null = null) {
    const now = performance.now();
    const same = kind !== null && kind === this.#lastEdit.kind && now - this.#lastEdit.at < EDIT_RUN;
    this.#lastEdit = { kind, at: now };
    if (!same) this.#keep(this.#viewer.snapshot());
  }

  recordDrawn(was: Partial<Drawn>) {
    this.#lastEdit = { kind: null, at: 0 };
    this.#keep(was);
  }

  clear() {
    [this.#past, this.#future] = [[], []];
    this.#lastEdit = { kind: null, at: 0 };
  }

  #keep(step: Step) {
    this.#past.push(step);
    if (this.#past.length > 200) this.#past.shift();
    this.#future = [];
  }

  #go(from: Step[], to: Step[]): boolean {
    const step = from.pop();
    if (!step) return false;
    to.push("making" in step ? this.#viewer.snapshot() : this.#viewer.drawn(step));
    this.#lastEdit = { kind: null, at: 0 };
    this.#viewer.restore(step);
    return true;
  }
}
