import type { Action } from "svelte/action";
import { slipOf } from "../engine/stage";

export const disclosure: Action<HTMLElement, () => void> = (node, initial) => {
  let close = initial;
  const button = () => node.querySelector<HTMLElement>("[aria-expanded]");
  const open = () => button()?.getAttribute("aria-expanded") === "true";

  const press = (e: PointerEvent) => {
    if (!open() || node.contains(e.target as Node)) return;
    close();
    const canvas = e.target;
    if (!(canvas instanceof HTMLCanvasElement) || e.button !== 0) return;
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
      e.stopPropagation();
      button()?.focus();
    }
  };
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
