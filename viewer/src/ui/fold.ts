export class Fold {
  #window: boolean;
  #full: boolean | null = null;
  #remember: (open: boolean) => void;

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

  fullScreen(on: boolean) {
    this.#full = on ? (this.#full ?? false) : null;
  }
}
