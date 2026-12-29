export interface Screen {
  enabled(): boolean;
  element(): Element | null;
  request(target: Element): Promise<void>;
  exit(): Promise<void>;
}

const documentScreen: Screen = {
  enabled: () => !!document.fullscreenEnabled && typeof Element.prototype.requestFullscreen === "function",
  element: () => document.fullscreenElement,
  request: (target) => target.requestFullscreen(),
  exit: () => document.exitFullscreen(),
};

type Way = "browser" | "window";

export class FullScreen {
  #way: Way | null = null;
  #target: Element;
  #change: (on: boolean) => void;
  #screen: Screen;

  constructor(target: Element, change: (on: boolean) => void, screen: Screen = documentScreen) {
    this.#target = target;
    this.#change = change;
    this.#screen = screen;
  }

  get on() {
    return this.#way !== null;
  }

  get way() {
    return this.#way;
  }

  async enter() {
    if (this.#way) return;
    this.#set("window");
    if (!this.#screen.enabled()) return;
    try {
      await this.#screen.request(this.#target);
      if (this.#way) this.#way = "browser";
    } catch {}
  }

  async leave() {
    if (!this.#way) return;
    const browser = this.#screen.element() === this.#target;
    this.#set(null);
    if (browser) await this.#screen.exit().catch(() => {});
  }

  toggle() {
    return this.on ? this.leave() : this.enter();
  }

  changed() {
    if (this.#way === "browser" && this.#screen.element() !== this.#target) this.#set(null);
  }

  #set(way: Way | null) {
    const was = this.on;
    this.#way = way;
    if (this.on !== was) this.#change(this.on);
  }
}
