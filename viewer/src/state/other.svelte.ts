import type { DebugState } from "../debug";
import type { Viewer } from "../state.svelte";
import { EXAMPLE, FILE, MAKING } from "./names";

/** The other body's figure as it is handed this one's view: what it has, and how it is shown. */
export interface Other {
  /** Whether it has the pose, the clip and the equipment of an own pose that a view names. */
  has(view: Partial<DebugState>): boolean;
  /** The pose it starts in, by key. */
  readonly startPose: string;
  /** Show a view, going there over `seconds`, placing an own pose anew; resolves whether it could. */
  take(view: Partial<DebugState>, seconds?: number): Promise<boolean>;
  /** The clip of that name at a time, where it shows it. */
  follow(clip: string | null, time: number): void;
}

/** What the other body follows of this one: its state, and its figure's pose, clip and own pose. */
type Source = Pick<Viewer, "state" | "figure">;

/**
 * Of a view what the other body is handed: not the points marked, which are on this one's skin, nor the file open or
 * the clip being made, which are written on it, and so is a pose or clip of these, which goes by its key; nor the
 * comparison of the sexes, this body's own. An example goes by its full key: its name alone could mean one of the file
 * open on the other body.
 */
export function viewBeside(view: DebugState): Partial<DebugState> {
  const { about: _a, marks: _m, file: _f, making: _c, compareBodies: _b, ...rest } = view;
  const exact = (ref: string) => (ref.includes("/") ? ref : EXAMPLE + ref);
  const { pose, clip, useFrom } = rest;
  if (pose) rest.pose = exact(pose);
  if (clip) rest.clip = { ...clip, name: exact(clip.name) };
  if (useFrom) rest.useFrom = written(useFrom.name) ? null : { ...useFrom, name: exact(useFrom.name) };
  return rest;
}

/**
 * Of a view what the other body is handed to take this one's place: as beside it (`viewBeside`), but a pose or a clip's
 * frame of the file open or of the clip being made goes along by its angles, without the equipment it was written for.
 */
export function viewInstead(view: DebugState): Partial<DebugState> {
  const rest = viewBeside(view);
  if (!written(rest.pose) && !written(rest.clip?.name)) return rest;
  return { ...rest, pose: null, clip: null, setup: null, hold: undefined, reach: undefined };
}

/**
 * What a figure shows of a pose or clip, cheap to read each frame: what another body takes of it (`Figure.take`). The
 * view chosen, the same for both figures, reaches the other apart. A state is replaced where it changes, so a
 * reference says it.
 */
export function shownOn({ useFrom, pose, clip, setup, own }: Viewer["figure"]): unknown[] {
  return [useFrom, pose, clip, setup, own.angles, own.rootTranslation, own.holds, own.reach];
}

/** Whether two of these (`shownOn`) are the same. */
export const alike = (a: unknown[], b: unknown[]) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

/** A key of the file open or of the clip being made. */
const written = (key?: string | null) => !!key && (key.startsWith(FILE) || key.startsWith(MAKING));

/**
 * What a body shows of a view handed to it: the view, or where it has none of the pose, clip or equipment the view
 * names, the pose it starts in, in the rest of the view; it lacks then. It has none of what is written on the other body
 * (a file open there, the clip being made), also where a file open on itself has one of that name.
 */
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

/**
 * The other body as it follows this one, by its figure: after each frame this one draws it takes the clip's time, and
 * the pose of its view where it changed, one handing at a time. `handed`: what it is handed of the view, to stand beside
 * this one or to take its place. `lacks` while it stands as it starts instead (the pane's note).
 */
export class OtherBody<F extends Other = Other> {
  lacks = $state(false);
  readonly figure: F;
  #source: Source;
  #handed: (view: DebugState) => Partial<DebugState>;
  #followed: unknown[] = []; // what was shown when the view was handed last (`shownOn`)
  #handing: Promise<void> = Promise.resolve();
  #busy = false;
  #again = false; // the view changed while it was handed
  #stopped = false;

  constructor(source: Source, figure: F, handed = viewBeside) {
    this.#source = source;
    this.figure = figure;
    this.#handed = handed;
  }

  /** Once the other body shows the view handed last. */
  get shown(): Promise<void> {
    return this.#handing;
  }

  /** Follow until the other body shows this one's view as it is by then, also where that changed meanwhile. */
  async caughtUp() {
    let last: Promise<void> | null = null;
    for (this.follow(); last !== this.#handing; this.follow()) {
      last = this.#handing;
      await last;
    }
  }

  /** After a frame this body drew: the clip's time, and the view where it changed. */
  follow() {
    const { clip, time } = this.#source.figure;
    this.figure.follow(clip, time);
    const view = shownOn(this.#source.figure);
    if (alike(view, this.#followed)) return;
    this.#followed = view;
    this.#hand();
  }

  /** It follows no more: a handing under way is the last. */
  stop() {
    this.#stopped = true;
  }

  // One handing at a time: a change meanwhile is handed on after it.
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
          const shown = await this.figure.take(view, this.#source.figure.passing); // there together with this one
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
