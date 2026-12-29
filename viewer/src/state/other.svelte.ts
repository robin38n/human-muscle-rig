import type { DebugState } from "../debug";
import type { Viewer } from "../state.svelte";
import { EXAMPLE, FILE, MAKING } from "./names";

export interface Other {
  has(view: Partial<DebugState>): boolean;
  readonly startPose: string;
  take(view: Partial<DebugState>, seconds?: number): Promise<boolean>;
  follow(clip: string | null, time: number): void;
}

type Source = Pick<Viewer, "state" | "figure">;

export function viewBeside(view: DebugState): Partial<DebugState> {
  const { about: _a, marks: _m, file: _f, making: _c, compareBodies: _b, ...rest } = view;
  const exact = (ref: string) => (ref.includes("/") ? ref : EXAMPLE + ref);
  const { pose, clip, useFrom } = rest;
  if (pose) rest.pose = exact(pose);
  if (clip) rest.clip = { ...clip, name: exact(clip.name) };
  if (useFrom) rest.useFrom = written(useFrom.name) ? null : { ...useFrom, name: exact(useFrom.name) };
  return rest;
}

export function viewInstead(view: DebugState): Partial<DebugState> {
  const rest = viewBeside(view);
  if (!written(rest.pose) && !written(rest.clip?.name)) return rest;
  return { ...rest, pose: null, clip: null, setup: null, hold: undefined, reach: undefined };
}

export function shownOn({ useFrom, pose, clip, setup, own }: Viewer["figure"]): unknown[] {
  return [useFrom, pose, clip, setup, own.angles, own.rootTranslation, own.holds, own.reach];
}

export const alike = (a: unknown[], b: unknown[]) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

const written = (key?: string | null) => !!key && (key.startsWith(FILE) || key.startsWith(MAKING));

export function shownBy(
  view: Partial<DebugState>,
  body: Pick<Other, "has" | "startPose">,
): { view: Partial<DebugState>; lacks: boolean } {
  if (!written(view.pose) && !written(view.clip?.name) && body.has(view)) return { view, lacks: false };
  return { view: standing(view, body), lacks: true };
}

const standing = (view: Partial<DebugState>, { startPose }: Pick<Other, "startPose">): Partial<DebugState> => ({
  ...view,
  ...{ pose: startPose, clip: null, useFrom: null, hold: undefined, reach: undefined },
});

export class OtherBody<F extends Other = Other> {
  lacks = $state(false);
  readonly figure: F;
  #source: Source;
  #handed: (view: DebugState) => Partial<DebugState>;
  #followed: unknown[] = [];
  #handing: Promise<void> = Promise.resolve();
  #busy = false;
  #again = false;
  #stopped = false;

  constructor(source: Source, figure: F, handed = viewBeside) {
    this.#source = source;
    this.figure = figure;
    this.#handed = handed;
  }

  get shown(): Promise<void> {
    return this.#handing;
  }

  async caughtUp() {
    let last: Promise<void> | null = null;
    for (this.follow(); last !== this.#handing; this.follow()) {
      last = this.#handing;
      await last;
    }
  }

  follow() {
    const { clip, time } = this.#source.figure;
    this.figure.follow(clip, time);
    const view = shownOn(this.#source.figure);
    if (alike(view, this.#followed)) return;
    this.#followed = view;
    this.#hand();
  }

  stop() {
    this.#stopped = true;
  }

  #hand() {
    if (this.#busy) {
      this.#again = true;
      return;
    }
    this.#busy = true;
    this.#handing = (async () => {
      try {
        do {
          this.#again = false;
          const { view, lacks } = shownBy(this.#handed(this.#source.state()), this.figure);
          const shown = await this.figure.take(view, this.#source.figure.passing);
          if (this.#stopped) return;
          if (!shown) await this.figure.take(standing(view, this.figure));
          this.lacks = lacks || !shown;
        } while (this.#again && !this.#stopped);
      } finally {
        this.#busy = false;
      }
    })();
  }
}
