// How a wait shows (LoadBar.svelte, and index.html before there is a figure), after studies of waiting and of progress bars.

/**
 * A bar once a load has gone on this long (ms). Up to a second a wait keeps the flow of thought and needs nothing;
 * past it, it needs feedback (Miller 1968; Card, Robertson and Mackinlay 1991; Nielsen 1993).
 */
export const SHOW_AFTER = 1000;

/** Once shown, a bar stays this long at least (ms), so that a load ending just after does not flash it. */
export const SHOW_AT_LEAST = 500;

/** The share a bar shows when it appears, a second into the work: under way, with its ribs in view. */
export const START = 0.1;

/**
 * The share of the bar filled for the share of the work done (0 to 1): from START, faster towards the end, which
 * people judge shorter than a bar that fills evenly, where a pause near the end feels longest. The rest after START
 * fills as "Power" of Harrison, Amento, Kuznetsov and Bell (2007), (x + 0.03 (1 - x))², rather than their steeper
 * "Fast Power", which keeps a long wait near empty for half of it. It rises with the work and is full when done.
 */
export function shownShare(done: number): number {
  const x = Math.min(1, Math.max(0, done));
  return START + (1 - START) * (x + 0.03 * (1 - x)) ** 2;
}

/**
 * Ribs in the fill run back against it (figure.css): such a bar feels about 11 % shorter, most of all where the ribs slow
 * down as it fills (Harrison, Yeo and Hudson 2010). Their speed for the share of the work done, as a share of that at the
 * start: a third of it at the end.
 */
export function ribRate(done: number): number {
  return 1 - (2 / 3) * shownShare(done);
}

/** A bar (figure.css, `.load-track`) as it is for the share of the work done; its ribs stay still for less motion. */
export function fill(track: HTMLElement, done: number) {
  const filled = track.firstElementChild as HTMLElement;
  track.setAttribute("aria-valuenow", String(Math.round(done * 100)));
  filled.style.width = `${shownShare(done) * 100}%`;
  for (const run of filled.firstElementChild!.getAnimations()) run.updatePlaybackRate(ribRate(done));
}
