export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

const GAP = 8;
const EDGE = 12;
const PAD = 4;

export function placeBeside(
  button: Box,
  rail: Box,
  stage: Box,
  size: { width: number; height: number },
  player = stage.bottom,
  edge = stage.right,
) {
  const foot = (stage.top + EDGE + size.height + EDGE > player ? stage.bottom : player) - EDGE;
  const after = rail.right + GAP;
  let left = Math.max(stage.left + EDGE, Math.min(after, stage.right - EDGE - size.width));
  const middle = (stage.left + stage.right) / 2;
  if (rail.left + rail.right > 2 * middle) {
    const before = rail.left - GAP - size.width;
    const onFigure = before < middle + (stage.bottom - stage.top) / 7;
    left = onFigure && after + size.width <= edge - EDGE ? after : Math.max(stage.left + EDGE, before);
  }
  let top = button.top - PAD;
  if (top + size.height > foot) top = Math.max(stage.top + EDGE, foot - size.height);
  return { left: left - button.left, top: top - button.top };
}

export function placeMenu(at: Box, room: Box, { width, height }: { width: number; height: number }) {
  const inside = (v: number, size: number, from: number, to: number) => Math.max(from + 8, Math.min(v, to - size - 8));
  const under = at.bottom + 2;
  const above = at.bottom > at.top && under + height > room.bottom - 8;
  return {
    left: inside(at.left + 2, width, room.left, room.right),
    top: inside(above ? at.top - 2 - height : under, height, room.top, room.bottom),
  };
}

export function beside(node: HTMLElement) {
  const button = node.parentElement!.querySelector<HTMLElement>(".rail-button")!;
  const rail = node.closest<HTMLElement>(".rail, .view-tools")!;
  const stage = node.closest<HTMLElement>(".stage")!;
  const place = () => {
    const at = placeBeside(
      button.getBoundingClientRect(),
      rail.getBoundingClientRect(),
      stage.getBoundingClientRect(),
      { width: node.offsetWidth, height: node.offsetHeight },
      stage.querySelector(".transport")?.getBoundingClientRect().top,
      document.documentElement.clientWidth,
    );
    node.style.left = `${at.left}px`;
    node.style.top = `${at.top}px`;
  };
  place();
  const sized = new ResizeObserver(place);
  sized.observe(node);
  sized.observe(stage);
  return { destroy: () => sized.disconnect() };
}
