// Full screen for the stage (Stage.svelte): the browser's (the Fullscreen API on the stage's element, so the panel, the
// page and the browser's bars go), or, where the API is missing or refused, the same layout filling the window. Its
// button leaves either; the browser's own ways (Escape among them) leave the browser's, and Stage.svelte gives Escape
// the window's.

/** What full screen needs of the document; a test gives its own. */
export interface Screen {
  /** The browser offers full screen for an element. */
  enabled(): boolean;
  /** The element in the browser's full screen, if any. */
  element(): Element | null;
  request(target: Element): Promise<void>;
  exit(): Promise<void>;
}

export const documentScreen: Screen = {
  enabled: () => !!document.fullscreenEnabled && typeof Element.prototype.requestFullscreen === "function",
  element: () => document.fullscreenElement,
  request: (target) => target.requestFullscreen(),
  exit: () => document.exitFullscreen(),
};

/** The browser's full screen, or the window filled. */
export type Way = "browser" | "window";

export class FullScreen {
  #way: Way | null = null;
  #target: Element;
  #change: (on: boolean) => void;
  #screen: Screen;

  /** `change` hears full screen begin and end, once each. */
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

  /**
   * Lays the stage out alone at once, then asks the browser, while the press that asked still counts as the user's;
   * where it cannot or will not, the window stays filled.
   */
  async enter() {
    if (this.#way) return;
    this.#set("window");
    if (!this.#screen.enabled()) return;
    try {
      await this.#screen.request(this.#target);
      if (this.#way) this.#way = "browser"; // unless it was left meanwhile
    } catch {
      // refused: the window stays filled
    }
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

  /** The browser's full screen changed (`fullscreenchange`): where the browser left it, it ends here too. */
  changed() {
    if (this.#way === "browser" && this.#screen.element() !== this.#target) this.#set(null);
  }

  #set(way: Way | null) {
    const was = this.on;
    this.#way = way;
    if (this.on !== was) this.#change(this.on);
  }
}
