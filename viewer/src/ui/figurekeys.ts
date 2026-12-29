import type { Action } from "svelte/action";
import { phone } from "./phone.svelte";
import { ownKey } from "./stagekeys";

function toFigure(canvas: HTMLCanvasElement) {
  if (document.activeElement === canvas) return;
  (document.activeElement as HTMLElement).blur();
  canvas.focus({ preventScroll: true });
}

export const buttonKeys: Action<HTMLElement, HTMLCanvasElement> = (node, canvas) => {
  node.addEventListener("mousedown", (e) => {
    const button = (e.target as Element).closest("button");
    if (phone.on || !button || button.closest('[role="tree"]')) return;
    e.preventDefault();
    toFigure(canvas);
  });
};

export const figureKeys: Action<HTMLElement, HTMLCanvasElement> = (node, canvas) => {
  const inMenu = (el: Element | null) => !!el?.closest('[role="menu"]');
  const isSlider = (el: Element | null) => !!el?.matches('[type="range"]');

  let byMouse: boolean;
  const use = (mouse: boolean) => canvas.classList.toggle("by-mouse", (byMouse = mouse));
  const pointer = () => use(true);
  const anyKey = (e: KeyboardEvent) => void (/^(Alt|Control|Meta|Shift)$/.test(e.key) || use(false));

  const press = (e: MouseEvent) => {
    const at = e.target as HTMLElement;
    if (phone.on || inMenu(at)) return;
    if (!isSlider(at)) {
      e.preventDefault();
      return toFigure(canvas);
    }
    window.addEventListener("mouseup", () => at.focus({ preventScroll: true }), { once: true });
  };
  const click = () => {
    const at = document.activeElement;
    if (byMouse && !phone.on && !inMenu(at) && !isSlider(at)) toFigure(canvas);
  };
  const key = (e: KeyboardEvent) => {
    const at = e.target as Element;
    if (e.defaultPrevented || inMenu(at) || ownKey(e, isSlider(at))) return;
    e.stopPropagation();
    if (!canvas.dispatchEvent(new KeyboardEvent(e.type, e))) e.preventDefault();
  };
  const keyUp = (e: KeyboardEvent) => void canvas.dispatchEvent(new KeyboardEvent(e.type, e));
  const leave = () => canvas.dispatchEvent(new FocusEvent("blur"));

  const on: [string, EventListener][] = [
    ["mousedown", press as EventListener],
    ["click", click],
    ["keydown", key as EventListener],
    ["keyup", keyUp as EventListener],
    ["focusout", leave],
  ];
  for (const [type, run] of on) node.addEventListener(type, run);
  window.addEventListener("pointerdown", pointer, true);
  window.addEventListener("wheel", pointer, { capture: true, passive: true });
  window.addEventListener("keydown", anyKey, true);
  use(document.activeElement !== canvas);
  if (!phone.on && document.activeElement === document.body) canvas.focus({ preventScroll: true });
  return {
    destroy() {
      for (const [type, run] of on) node.removeEventListener(type, run);
      window.removeEventListener("pointerdown", pointer, true);
      window.removeEventListener("wheel", pointer, true);
      window.removeEventListener("keydown", anyKey, true);
    },
  };
};
