import type { CameraAction } from "./navigate";

export const HOLD_DELAY = 300;
export const HOLD_RATE = { orbit: 6, pan: 6, zoom: 3 } as const;
const FRAME_MOST = 100;

type Held = Extract<CameraAction, { kind: keyof typeof HOLD_RATE }>;

export const holds = (action: CameraAction): action is Held => action.kind in HOLD_RATE;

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

export class Hold {
  #act: (action: CameraAction, step: boolean) => void;
  #clock: Clock;
  #action: Held | null = null;
  #last = 0;
  #frame = 0;

  constructor(act: (action: CameraAction, step: boolean) => void, clock: Clock = browserClock) {
    this.#act = act;
    this.#clock = clock;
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

export class KeyHold {
  #hold: Hold;
  #keys = new Map<string, string | null>();
  #moving: string | null = null;

  constructor(hold: Hold) {
    this.#hold = hold;
  }

  down(code: string, action: CameraAction | null, modifier: string | null, repeat: boolean): boolean {
    if (this.#keys.has(code)) return true;
    if (!action || !holds(action)) return false;
    if (repeat) return true;
    this.#keys.set(code, modifier);
    this.#moving = code;
    this.#hold.press(action);
    return true;
  }

  up(code: string, key: string) {
    if (this.#moving !== null && (code === this.#moving || key === this.#keys.get(this.#moving))) this.#stop();
    this.#keys.delete(code);
  }

  clear() {
    this.#stop();
    this.#keys.clear();
  }

  #stop() {
    this.#hold.release();
    this.#moving = null;
  }
}
