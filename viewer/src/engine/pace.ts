// Whether the graphics card keeps up: told of every frame of the page, drawn on or not, by what the frame after it is late.

const MANY = 24; // drawn frames judged at once: half a second of a turn, most of a second where it is slow
const FEW = 8; // frames on which nothing is drawn, from which the display's own pace is known
const LATE = 1.5; // times that pace: a frame is left out more often than not
const SMOOTH = 1 / 50; // seconds a frame may take on any display

const middle = (of: number[]) => [...of].sort((a, b) => a - b)[of.length >> 1];

export class Pace {
  #still: number[] = []; // seconds from frames on which nothing was drawn to the next
  #drawn: number[] = []; // and from those that were drawn on
  #last: { drawn: boolean; work: number } | null = null;

  /**
   * A frame of the page begins, `seconds` after the one before it: whether the graphics card has fallen behind over the
   * last ones that were drawn on. It is then judged anew.
   */
  behind(seconds: number): boolean {
    const last = this.#last;
    this.#last = null;
    if (!last) return false;
    if (!last.drawn) {
      this.#still.push(seconds);
      if (this.#still.length > MANY) this.#still.shift();
      return false;
    }
    if (last.work > seconds / 2) return false; // the page's own work held it up
    this.#drawn.push(seconds);
    if (this.#drawn.length < MANY || this.#still.length < FEW) return false;
    // a phone that saves its battery shows thirty frames a second, whatever is drawn on them
    const late = middle(this.#drawn) > Math.max(SMOOTH, LATE * middle(this.#still));
    this.#drawn = [];
    return late;
  }

  /** The frame ends: whether it was drawn on, and the seconds of work the page had with it besides the drawing. */
  end(drawn: boolean, work: number) {
    this.#last = { drawn, work };
  }
}
