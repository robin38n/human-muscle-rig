export interface Pane {
  x: number;
  y: number;
  width: number;
  height: number;
}

export const STACK_BELOW = 320;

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

export function paneAt(panes: Pane[], x: number, y: number): number {
  const i = panes.findIndex((p) => x < p.x + p.width && y < p.y + p.height);
  return i < 0 ? panes.length - 1 : i;
}
