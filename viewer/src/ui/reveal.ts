// When the bar over the figure shows (Stage.svelte): at first, while the pointer moves over the stage and for IDLE ms
// after it rests, and for as long as the pointer is over the bar, a menu of the bar is open or focus is in it (or on the
// skip link before it). Escape hides it until the pointer moves again (WCAG 1.4.13: hoverable, persistent,
// dismissible). It shows and hides at once.

export const IDLE = 3000; // ms after the pointer rests before the bar goes

/** Timers, the window's unless a test gives its own. */
export interface Timers {
  set(run: () => void, ms: number): unknown;
  clear(id: unknown): void;
}

const windowTimers: Timers = {
  set: (run, ms) => setTimeout(run, ms),
  clear: (id) => clearTimeout(id as ReturnType<typeof setTimeout>),
};

export class Reveal {
  #shown = true;
  #over = false;
  #focus = false;
  #menu = false;
  #timer: unknown = null;
  #change: (shown: boolean) => void;
  #timers: Timers;

  /** `change` hears every change; the bar shows at first and goes IDLE ms later unless something holds it. */
  constructor(change: (shown: boolean) => void, timers: Timers = windowTimers) {
    this.#change = change;
    this.#timers = timers;
    this.#rest();
  }

  get shown() {
    return this.#shown;
  }

  /** The pointer moved over the stage. */
  moved() {
    this.#set(true);
    this.#rest();
  }

  /** The pointer came onto the bar or left it. */
  over(on: boolean) {
    this.#over = on;
    if (on) this.#set(true);
    this.#rest();
  }

  /** Focus came into the bar (or onto the skip link) or left it. */
  focus(on: boolean) {
    this.#focus = on;
    if (on) this.#set(true);
    this.#rest();
  }

  /** A menu of the bar opened, or none is open any more. */
  menu(on: boolean) {
    this.#menu = on;
    if (on) this.#set(true);
    this.#rest();
  }

  /** Escape: the bar goes at once, unless focus is in it or a menu of it is open. */
  dismiss(): boolean {
    if (!this.#shown || this.#held()) return false;
    this.#timers.clear(this.#timer);
    this.#set(false);
    return true;
  }

  stop() {
    this.#timers.clear(this.#timer);
  }

  #held = () => this.#over || this.#focus || this.#menu;

  // wait IDLE ms from now, then go unless held
  #rest() {
    this.#timers.clear(this.#timer);
    this.#timer = this.#timers.set(() => {
      if (!this.#held()) this.#set(false);
    }, IDLE);
  }

  #set(shown: boolean) {
    if (shown === this.#shown) return;
    this.#shown = shown;
    this.#change(shown);
  }
}
