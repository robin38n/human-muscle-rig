export const SHOW_AFTER = 1000;

export const SHOW_AT_LEAST = 500;

export const START = 0.1;

export function shownShare(done: number): number {
  const x = Math.min(1, Math.max(0, done));
  return START + (1 - START) * (x + 0.03 * (1 - x)) ** 2;
}

export function ribRate(done: number): number {
  return 1 - (2 / 3) * shownShare(done);
}

export function fill(track: HTMLElement, done: number) {
  const filled = track.firstElementChild as HTMLElement;
  track.setAttribute("aria-valuenow", String(Math.round(done * 100)));
  filled.style.width = `${shownShare(done) * 100}%`;
  for (const run of filled.firstElementChild!.getAnimations()) run.updatePlaybackRate(ribRate(done));
}
