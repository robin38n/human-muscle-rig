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
 * edge. A rail in the right half of the stage has it on its left.
 */
export function placeBeside(button: Box, rail: Box, stage: Box, size: { width: number; height: number }) {
  const mirrored = rail.left + rail.right > stage.left + stage.right;
  let left = mirrored ? Math.max(stage.left + EDGE, rail.left - GAP - size.width) : rail.right + GAP;
  if (left + size.width > stage.right - EDGE) left = Math.max(stage.left + EDGE, stage.right - EDGE - size.width);
  let top = button.top - PAD;
  if (top + size.height > stage.bottom - EDGE) top = Math.max(stage.top + EDGE, stage.bottom - EDGE - size.height);
  return { left: left - button.left, top: top - button.top };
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
