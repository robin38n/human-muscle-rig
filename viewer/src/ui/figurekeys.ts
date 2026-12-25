import type { Action } from "svelte/action";
import { phone } from "./phone.svelte";
import { ownKey } from "./stagekeys";

/**
 * Svelte action for what stands over the figure, given the figure's canvas, which has the focus from the start and with it
 * the stage's keys. The mouse on a control here leaves both with the figure; a slider alone takes the focus, to be dragged.
 * A control that has it, by the keyboard or a drag, keeps the keys it uses (`ownKey`), and any other is the figure's. A
 * phone has no keys: there nothing takes the focus.
 */
export const figureKeys: Action<HTMLElement, HTMLCanvasElement> = (node, canvas) => {
  const inMenu = (el: Element | null) => !!el?.closest('[role="menu"]'); // it keeps the focus and every key
  const isSlider = (el: Element | null) => !!el?.matches('[type="range"]');

  // what was used last, the mouse or a key: the figure's ring shows for a key alone (styles/base.css)
  let byMouse: boolean;
  const use = (mouse: boolean) => canvas.classList.toggle("by-mouse", (byMouse = mouse));
  const pointer = () => use(true);
  const anyKey = (e: KeyboardEvent) => void (/^(Alt|Control|Meta|Shift)$/.test(e.key) || use(false));

  const take = () => {
    if (document.activeElement === canvas) return;
    (document.activeElement as HTMLElement).blur(); // to nowhere first: a flyout closes as focus goes elsewhere
    canvas.focus({ preventScroll: true });
  };
  const press = (e: MouseEvent) => {
    const at = e.target as HTMLElement;
    if (phone.on || inMenu(at)) return;
    if (!isSlider(at)) {
      e.preventDefault();
      return take();
    }
    // Safari takes the focus from the figure for it and gives it none
    window.addEventListener("mouseup", () => at.focus({ preventScroll: true }), { once: true });
  };
  // a label gives its box the focus as it is clicked
  const click = () => {
    const at = document.activeElement;
    if (byMouse && !phone.on && !inMenu(at) && !isSlider(at)) take();
  };
  const key = (e: KeyboardEvent) => {
    const at = e.target as Element;
    if (e.defaultPrevented || inMenu(at) || ownKey(e, isSlider(at))) return;
    e.stopPropagation(); // the window hears the figure's
    if (!canvas.dispatchEvent(new KeyboardEvent(e.type, e))) e.preventDefault();
  };
  const keyUp = (e: KeyboardEvent) => void canvas.dispatchEvent(new KeyboardEvent(e.type, e));
  const leave = () => canvas.dispatchEvent(new FocusEvent("blur")); // a key held down is held no more

  const on: [string, EventListener][] = [
    ["mousedown", press as EventListener],
    ["click", click],
    ["keydown", key as EventListener],
    ["keyup", keyUp as EventListener],
    ["focusout", leave],
  ];
  for (const [type, run] of on) node.addEventListener(type, run);
  window.addEventListener("pointerdown", pointer, true);
  window.addEventListener("keydown", anyKey, true);
  use(document.activeElement !== canvas);
  if (!phone.on && document.activeElement === document.body) canvas.focus({ preventScroll: true });
  return {
    destroy() {
      for (const [type, run] of on) node.removeEventListener(type, run);
      window.removeEventListener("pointerdown", pointer, true);
      window.removeEventListener("keydown", anyKey, true);
    },
  };
};
