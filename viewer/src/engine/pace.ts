const MANY = 24;
const FEW = 8;
const LATE = 1.5;
const SMOOTH = 1 / 50;
const HITCH = 0.1;

export class Pace {
  #still: number[] = [];
  #drawn = { many: 0, seconds: 0, card: 0 };
  #began = 0;
  #last: { drawn: boolean; ended: number } | null = null;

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
    const drawn = this.#drawn;
    drawn.many++;
    drawn.seconds += seconds;
    if (busy) drawn.card += Math.min(Math.max(now - last.ended, 0), seconds);
    if (drawn.many < MANY || this.#still.length < FEW) return false;
    this.#drawn = { many: 0, seconds: 0, card: 0 };
    const pace = [...this.#still].sort((a, b) => a - b)[this.#still.length >> 1];
    return drawn.seconds / drawn.many > Math.max(SMOOTH, LATE * pace) && drawn.card > drawn.seconds / 2;
  }

  end(drawn: boolean, now: number) {
    this.#last = { drawn, ended: now };
  }
}
