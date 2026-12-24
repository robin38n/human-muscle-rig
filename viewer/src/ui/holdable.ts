import type { Action } from "svelte/action";
import { Hold, holds } from "../engine/hold";
import type { CameraAction } from "../engine/navigate";

/**
 * Svelte action for a button that moves the view by `act` (`step`: by one step, else by a share of one). One of orbit, pan
 * or zoom steps as it is pressed, by the pointer, Enter or Space, and moves on while it is held (engine/hold.ts), until it
 * is let go, the pointer or focus leaves it or the window loses it; the click that ends the press steps no more. Any other
 * acts by its click alone, as does each for assistive technology.
 */
export function holdable(act: (action: CameraAction, step: boolean) => void): Action<HTMLButtonElement, CameraAction> {
  const hold = new Hold(act);
  return (node, initial) => {
    let action = initial;
    let pressed = false;
    const press = () => ((pressed = true), hold.press(action));
    const letGo = () => {
      hold.release();
      setTimeout(() => (pressed = false)); // after the click that ends the press
    };
    const down = (e: PointerEvent) => e.button === 0 && holds(action) && press();
    const key = (e: KeyboardEvent) => {
      if ((e.key !== "Enter" && e.key !== " ") || !holds(action)) return;
      e.preventDefault();
      if (!e.repeat) press();
    };
    const keyUp = (e: KeyboardEvent) => (e.key === "Enter" || e.key === " ") && letGo();
    const click = () => (pressed ? undefined : act(action, true));
    const on: [string, EventListener][] = [
      ["pointerdown", down as EventListener],
      ["pointerup", letGo],
      ["pointercancel", letGo],
      ["pointerleave", letGo],
      ["keydown", key as EventListener],
      ["keyup", keyUp as EventListener],
      ["blur", letGo],
      ["click", click],
    ];
    for (const [type, run] of on) node.addEventListener(type, run);
    window.addEventListener("blur", letGo);
    return {
      update: (next) => (action = next),
      destroy() {
        hold.release();
        for (const [type, run] of on) node.removeEventListener(type, run);
        window.removeEventListener("blur", letGo);
      },
    };
  };
}
