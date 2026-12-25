import type { Action } from "svelte/action";
import { slipOf } from "../engine/stage";

/**
 * Svelte action for a menu that a button opens (the disclosure pattern: the button's `aria-expanded` says whether it is
 * open), on the element that holds both: a press outside it and focus that leaves it close the menu, and on the figure
 * the press is no click then, but may go on to turn it; Escape closes it and gives focus back to the button where focus
 * was in it, and is no one else's (`defaultPrevented`).
 */
export const disclosure: Action<HTMLElement, () => void> = (node, initial) => {
  let close = initial;
  const button = () => node.querySelector<HTMLElement>("[aria-expanded]");
  const open = () => button()?.getAttribute("aria-expanded") === "true";

  const press = (e: PointerEvent) => {
    if (!open() || node.contains(e.target as Node)) return;
    close();
    const canvas = e.target;
    if (!(canvas instanceof HTMLCanvasElement) || e.button !== 0) return;
    // the stage hears of a press that was broken off, not of one let go where it began (engine/stage.ts)
    const letGo = (up: PointerEvent) => {
      const moved = Math.hypot(up.clientX - e.clientX, up.clientY - e.clientY) >= slipOf(e);
      if (moved || up.pointerId !== e.pointerId) return;
      up.stopPropagation();
      canvas.dispatchEvent(new PointerEvent("pointercancel", up));
    };
    window.addEventListener("pointerup", letGo, { capture: true, once: true });
  };
  const key = (e: KeyboardEvent) => {
    if (e.key !== "Escape" || !open()) return;
    const inside = node.contains(document.activeElement);
    e.preventDefault();
    close();
    if (inside) {
      e.stopPropagation(); // the Escape is this menu's
      button()?.focus();
    }
  };
  // to another control outside; focus that goes nowhere (a click on the menu's padding) leaves it open
  const leave = (e: FocusEvent) => {
    if (open() && e.relatedTarget instanceof Node && !node.contains(e.relatedTarget)) close();
  };

  window.addEventListener("pointerdown", press);
  window.addEventListener("keydown", key);
  node.addEventListener("focusout", leave);
  return {
    update(next) {
      close = next;
    },
    destroy() {
      window.removeEventListener("pointerdown", press);
      window.removeEventListener("keydown", key);
      node.removeEventListener("focusout", leave);
    },
  };
};
