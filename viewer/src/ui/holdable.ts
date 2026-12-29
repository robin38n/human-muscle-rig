import type { Action } from "svelte/action";
import { Hold, holds } from "../engine/hold";
import type { CameraAction } from "../engine/navigate";

export function holdable(act: (action: CameraAction, step: boolean) => void): Action<HTMLButtonElement, CameraAction> {
  const hold = new Hold(act);
  return (node, initial) => {
    let action = initial;
    let pressed = false;
    const press = () => ((pressed = true), hold.press(action));
    const letGo = () => {
      hold.release();
      setTimeout(() => (pressed = false));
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
