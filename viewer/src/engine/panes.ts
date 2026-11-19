// The stage drawn once, or twice for the comparison: two panes that share one camera.

/** A rectangle of the canvas in CSS pixels, from its top left corner. */
export interface Pane {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Below this stage width (a half would be under 160 px) the panes lie one above the other, the full model on top. */
export const STACK_BELOW = 320;

/** The panes of a canvas: one, or two halves (side by side, or stacked when the stage is narrow). */
export function panesOf(width: number, height: number, split: boolean): Pane[] {
  if (!split) return [{ x: 0, y: 0, width, height }];
  if (width < STACK_BELOW) {
    const top = Math.floor(height / 2);
    return [
      { x: 0, y: 0, width, height: top },
      { x: 0, y: top, width, height: height - top },
    ];
  }
  const left = Math.floor(width / 2);
  return [
    { x: 0, y: 0, width: left, height },
    { x: left, y: 0, width: width - left, height },
  ];
}

/** The pane a canvas position lies in; one outside the canvas belongs to the nearest. */
export function paneAt(panes: Pane[], x: number, y: number): number {
  const i = panes.findIndex((p) => x < p.x + p.width && y < p.y + p.height);
  return i < 0 ? panes.length - 1 : i;
}
