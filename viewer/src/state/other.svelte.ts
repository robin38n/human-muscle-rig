import type { DebugState } from "../debug";
import type { Viewer } from "../state.svelte";
import { FILE, MAKING } from "./names";

/** The other body's figure as the comparison of the sexes drives it: what it has, and how it is shown. */
export interface Other {
  /** Whether it has the pose, the clip and the equipment of an own pose that a view names. */
  has(view: Partial<DebugState>): boolean;
  /** The pose it starts in, by key. */
  readonly startPose: string;
  /** Show a view, placing an own pose anew; resolves whether it could. */
  take(view: Partial<DebugState>): Promise<boolean>;
  /** The clip of that name at a time, where it shows it. */
  follow(clip: string | null, time: number): void;
}

/** What the other body follows of this one: its state, and its figure's pose, clip and own pose. */
type Source = Pick<Viewer, "state" | "figure">;

/**
 * Of a view what the other body is handed: not the points marked, which are on this one's skin, nor the file open or
 * the clip being made, which are written on it, and so is a pose or clip of these, which goes by its key; nor the
 * comparison of the sexes, this body's own.
 */
export function viewBeside(view: DebugState): Partial<DebugState> {
  const { about: _a, marks: _m, file: _f, making: _c, compareBodies: _b, ...rest } = view;
  if (written(rest.useFrom?.name)) rest.useFrom = null;
  return rest;
}

/** A key of the file open or of the clip being made. */
export const written = (key?: string | null) => !!key && (key.startsWith(FILE) || key.startsWith(MAKING));

/**
 * What a body shows of a view handed to it: the view, or where it has none of the pose, clip or equipment the view
 * names (another body's file, clip being made or library), the pose it starts in, in the rest of the view; it lacks then.
 */
export function shownBy(
  view: Partial<DebugState>,
  body: Pick<Other, "has" | "startPose">,
): { view: Partial<DebugState>; lacks: boolean } {
  if (body.has(view)) return { view, lacks: false };
  const start = { pose: body.startPose, clip: null, useFrom: null, hold: undefined, reach: undefined };
  return { view: { ...view, ...start }, lacks: true };
}

/** What the other body in the comparison of the sexes shows of this one's view, and whether it lacks something. */
export function otherView(state: DebugState, other: Pick<Other, "has" | "startPose">) {
  return shownBy(viewBeside(state), other);
}

/**
 * The other body beside this one, by its figure: after each frame this one draws it takes the clip's time, and the pose
 * of its view where it changed, one handing at a time. `lacks` while it stands as it starts instead (the pane's note).
 */
export class OtherBody<F extends Other = Other> {
  lacks = $state(false);
  readonly figure: F;
  #source: Source;
  #followed: unknown[] = []; // the view handed last, as `#key` reads it
  #handing: Promise<void> = Promise.resolve();
  #busy = false;
  #again = false; // the view changed while it was handed
  #stopped = false;

  constructor(source: Source, figure: F) {
    this.#source = source;
    this.figure = figure;
  }

  /** Once the other body shows the view handed last. */
  get shown(): Promise<void> {
    return this.#handing;
  }

  /** After a frame this body drew: the clip's time, and the view where it changed. */
  follow() {
    const { clip, time } = this.#source.figure;
    this.figure.follow(clip, time);
    const view = this.#key();
    if (view.length === this.#followed.length && view.every((v, i) => Object.is(v, this.#followed[i]))) return;
    this.#followed = view;
    this.#hand();
  }

  /** The comparison is left: a handing under way is the last. */
  stop() {
    this.#stopped = true;
  }

  // What the view handed depends on, cheap to read each frame: what the other body shows of it (`Figure.take`); the
  // view chosen, the same for both figures, reaches it apart. A state of the source is replaced where it changes, so a
  // reference says it.
  #key(): unknown[] {
    const { useFrom, pose, clip, setup, own } = this.#source.figure;
    return [useFrom, pose, clip, setup, own.angles, own.rootTranslation, own.holds, own.reach];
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
          const { view, lacks } = otherView(this.#source.state(), this.figure);
          const shown = await this.figure.take(view);
          if (!this.#stopped) this.lacks = lacks || !shown;
        } while (this.#again && !this.#stopped);
      } finally {
        this.#busy = false;
      }
    })();
  }
}
