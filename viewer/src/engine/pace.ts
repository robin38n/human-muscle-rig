// Whether the graphics card keeps up: told of every frame of the page, drawn on or not, by how late the frames after them
// are and what the card was at meanwhile.

const MANY = 24; // drawn frames judged at once: half a second of a turn, most of a second where it is slow
const FEW = 8; // frames on which nothing is drawn, from which the display's own pace is known
const LATE = 1.5; // times that pace: every other frame is left out
const SMOOTH = 1 / 50; // seconds a frame may take on any display
const HITCH = 0.1; // seconds a frame counts for at most, so that a single stop does not tell

export class Pace {
  #still: number[] = []; // seconds from frames on which nothing was drawn to the next
  // of the frames that were drawn on: how many, the seconds to the next, and how many of these were the card's
  #drawn = { many: 0, seconds: 0, card: 0 };
  #began = 0;
  #last: { drawn: boolean; ended: number } | null = null;

  /**
   * A frame of the page begins, by the clock `now` in seconds, and the card is still `busy` with what was drawn or not:
   * whether it has fallen behind over the last frames that were drawn on. It is then judged anew.
   */
  behind(now: number, busy: boolean): boolean {
    const seconds = Math.min(now - this.#began, HITCH);
    const last = this.#last;
    [this.#began, this.#last] = [now, null];
    if (!last) return false;
    if (!last.drawn) {
      this.#still.push(seconds);
      if (this.#still.length > MANY) this.#still.shift();
      return false;
    }
    // The page's own work holds frames up too. The card's is the time it had to itself, from the end of the one frame to the
    // beginning of the other, where it is not done by then. (A drag is worked on after that beginning, before this is called.)
    const drawn = this.#drawn;
    drawn.many++;
    drawn.seconds += seconds;
    if (busy) drawn.card += Math.min(Math.max(now - last.ended, 0), seconds);
    if (drawn.many < MANY || this.#still.length < FEW) return false;
    this.#drawn = { many: 0, seconds: 0, card: 0 };
    // by the mean: browsers let a slow card have two or three frames at once and then none for a while. A phone that saves
    // its battery shows thirty a second, whatever is drawn on them.
    const pace = [...this.#still].sort((a, b) => a - b)[this.#still.length >> 1];
    return drawn.seconds / drawn.many > Math.max(SMOOTH, LATE * pace) && drawn.card > drawn.seconds / 2;
  }

  /** The page is done with the frame, by the same clock: whether it was drawn on. */
  end(drawn: boolean, now: number) {
    this.#last = { drawn, ended: now };
  }
}
