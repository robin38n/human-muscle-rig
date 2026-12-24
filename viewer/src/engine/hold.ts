import type { CameraAction } from "./navigate";

// Holding a camera key on the stage or a button of the View menu: one step at once, as a tap; held past HOLD_DELAY it
// moves on at a steady speed, frame by frame, until let go. The key's own repeat is not used: its rate is the
// system's, and a step at every repeat turns far too fast.

export const HOLD_DELAY = 300; // ms a press waits before it moves on, so that a tap steps once
/** Steps a second while held: orbit 90° a second (a turn in 4 s), pan 30 % of the figure, zoom about 2× closer. */
export const HOLD_RATE = { orbit: 6, pan: 6, zoom: 3 } as const;
const FRAME_MOST = 100; // ms a single frame moves for, so that a page that stalled does not jump

type Held = Extract<CameraAction, { kind: keyof typeof HOLD_RATE }>;

/** Whether an action moves on while held: orbit, pan and zoom; presets, fit and reset do not. */
export const holds = (action: CameraAction): action is Held => action.kind in HOLD_RATE;

/** A share `f` of an action's step. */
export function share(action: Held, f: number): Held {
  switch (action.kind) {
    case "orbit":
      return { ...action, left: action.left * f, up: action.up * f };
    case "pan":
      return { ...action, right: action.right * f, up: action.up * f };
    case "zoom":
      return { kind: "zoom", factor: action.factor ** f };
  }
}

/** Time and frames, the browser's unless a test gives its own. */
interface Clock {
  now(): number;
  frame(run: () => void): number;
  cancel(id: number): void;
}

const browserClock: Clock = {
  now: () => performance.now(),
  frame: (run) => requestAnimationFrame(run),
  cancel: (id) => cancelAnimationFrame(id),
};

/** One press held at a time: `press` steps at once and, for orbit, pan and zoom, moves on while held; `release` stops. */
export class Hold {
  #act: (action: CameraAction, step: boolean) => void;
  #clock: Clock;
  #action: Held | null = null;
  #last = 0; // when the motion was last drawn to (the end of the wait at first)
  #frame = 0;

  /** `act` hears each step, and then (not `step`) the shares of steps that make the motion. */
  constructor(act: (action: CameraAction, step: boolean) => void, clock: Clock = browserClock) {
    this.#act = act;
    this.#clock = clock;
  }

  get moving() {
    return this.#action !== null;
  }

  press(action: CameraAction) {
    this.release();
    this.#act(action, true);
    if (!holds(action)) return;
    this.#action = action;
    this.#last = this.#clock.now() + HOLD_DELAY;
    this.#frame = this.#clock.frame(this.#tick);
  }

  release() {
    if (this.#action) this.#clock.cancel(this.#frame);
    this.#action = null;
  }

  #tick = () => {
    const action = this.#action;
    if (!action) return;
    const now = this.#clock.now();
    if (now > this.#last) {
      const ms = Math.min(now - this.#last, FRAME_MOST);
      this.#act(share(action, (HOLD_RATE[action.kind] * ms) / 1000), false);
      this.#last = now;
    }
    this.#frame = this.#clock.frame(this.#tick);
  };
}

/**
 * The stage's camera keys held down. A key that starts a hold is remembered until its keyup, and every keydown of it
 * meanwhile (the system's repeat) is the hold's, so that a plain arrow left held after Shift or Option is let go does
 * not start stepping through the poses. Letting go of the key, or of the Shift or Option it moves with, stops it.
 */
export class KeyHold {
  #hold: Hold;
  #keys = new Map<string, string | null>(); // the code of each key that started a hold, and the modifier it needs
  #moving: string | null = null;

  constructor(hold: Hold) {
    this.#hold = hold;
  }

  /**
   * A keydown with the camera's action for it (null for none): true when the hold takes it, so that the caller
   * prevents it; false leaves it to others (a preset, a pose step).
   */
  down(code: string, action: CameraAction | null, modifier: string | null, repeat: boolean): boolean {
    if (this.#keys.has(code)) return true;
    if (!action || !holds(action)) return false;
    if (repeat) return true; // held before the stage had focus: it waits for a fresh press
    this.#keys.set(code, modifier);
    this.#moving = code;
    this.#hold.press(action);
    return true;
  }

  /** A keyup, by its code and key (`Shift`, `Alt` for a modifier). */
  up(code: string, key: string) {
    if (this.#moving !== null && (code === this.#moving || key === this.#keys.get(this.#moving))) this.#stop();
    this.#keys.delete(code);
  }

  /** Focus left or the window lost it: nothing is held any more. */
  clear() {
    this.#stop();
    this.#keys.clear();
  }

  #stop() {
    this.#hold.release();
    this.#moving = null;
  }
}
