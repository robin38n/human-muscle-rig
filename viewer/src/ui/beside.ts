/** A box on the screen, as `getBoundingClientRect` gives it. */
export interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

const GAP = 8; // from the rail
const EDGE = 12; // kept from the stage's edges
const PAD = 4; // the rail's padding: a flyout's top in line with the rail's edge above its button

/**
 * Where a flyout of the rail goes, relative to its button: beside the rail with its top in line with the button's,
 * moved up where it would pass the stage's foot and to the left (over the rail) where it would pass the stage's right
 * edge. A rail in the right half of the stage has it on its left, or on its right, over what lies beside the stage, where
 * it would lie on the figure and the page (`edge`: its right edge) has room for it. `player`: the top of what plays a clip
 * at the stage's foot, which it leaves in view where there is room.
 */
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
    const onFigure = before < middle + (stage.bottom - stage.top) / 7; // as far as one that stands reaches
    left = onFigure && after + size.width <= edge - EDGE ? after : Math.max(stage.left + EDGE, before);
  }
  let top = button.top - PAD;
  if (top + size.height > foot) top = Math.max(stage.top + EDGE, foot - size.height);
  return { left: left - button.left, top: top - button.top };
}

/**
 * Where a menu goes in the page: under what it was asked for at, a place or the control that opens it, and all of it in
 * `room`. Where the foot of that is too near, a control has it above, and at a place it moves up.
 */
export function placeMenu(at: Box, room: Box, { width, height }: { width: number; height: number }) {
  const inside = (v: number, size: number, from: number, to: number) => Math.max(from + 8, Math.min(v, to - size - 8));
  const under = at.bottom + 2;
  const above = at.bottom > at.top && under + height > room.bottom - 8;
  return {
    left: inside(at.left + 2, width, room.left, room.right),
    top: inside(above ? at.top - 2 - height : under, height, room.top, room.bottom),
  };
}

/** Svelte action for a flyout of the rail (ui/RailMenu.svelte): placed beside it, again whenever its size changes. */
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
