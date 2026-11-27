// Whether the rail of tools over the figure is unfolded (ui/Toolbar.svelte): in a normal window as it was last left,
// shown at the first visit; in full screen folded at each entry, apart from the window's choice, which comes back when
// full screen ends.

export class Fold {
  #window: boolean;
  #full: boolean | null = null; // in full screen its own state, else null
  #remember: (open: boolean) => void;

  /** `open`: as the window left it last; `remember` keeps the window's choice. */
  constructor(open: boolean, remember: (open: boolean) => void = () => {}) {
    this.#window = open;
    this.#remember = remember;
  }

  get open() {
    return this.#full ?? this.#window;
  }

  set(open: boolean) {
    if (this.#full !== null) this.#full = open;
    else if (open !== this.#window) {
      this.#window = open;
      this.#remember(open);
    }
  }

  toggle() {
    this.set(!this.open);
  }

  /** Full screen began or ended. */
  fullScreen(on: boolean) {
    this.#full = on ? (this.#full ?? false) : null;
  }
}
