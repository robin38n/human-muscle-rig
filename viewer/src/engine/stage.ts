import { Hold, KeyHold } from "./hold";
import {
  type CameraAction,
  type Drag,
  type ScrollUse,
  dragAction,
  dragOf,
  keyAction,
  pinchActions,
  wheelAction,
  wheelSense,
} from "./navigate";

interface Place {
  x: number;
  y: number;
}

export interface StageInput {
  act(action: CameraAction, byKey: boolean, step: boolean): void;
  scrollUse(): ScrollUse;
  free(): boolean;
  click(at: Place, twice: boolean): void;
  menu(at: Place | null): void;
  hover(at: Place | null): void;
}

const modifierOf = (e: KeyboardEvent) => (e.key.startsWith("Arrow") && e.shiftKey ? "Shift" : null);

interface GestureLike extends UIEvent {
  scale: number;
  clientX: number;
  clientY: number;
}

export const slipOf = ({ pointerType }: PointerEvent) => (pointerType === "touch" ? 10 : 5);
const TWICE = 400;
const REST = 500;

function wirePointer(canvas: HTMLCanvasElement, input: StageInput) {
  const down = new Map<number, Place>();
  let press: (Place & { id: number; button: number; drag: Drag; slip: number; moving: boolean; menu: boolean }) | null =
    null;
  let clicked: (Place & { time: number }) | null = null;
  let resting: ReturnType<typeof setTimeout> | undefined;

  const end = () => {
    clearTimeout(resting);
    press = null;
    delete canvas.dataset.drag;
  };
  const apart = (a: Place, b: Place) => Math.hypot(a.x - b.x, a.y - b.y);

  canvas.addEventListener("pointerdown", (e) => {
    input.hover(null);
    const at = { x: e.clientX, y: e.clientY };
    const touch = e.pointerType === "touch";
    const drag = dragOf(e.button, e);
    if (!input.free() || !drag) return;
    canvas.setPointerCapture(e.pointerId);
    down.set(e.pointerId, at);
    end();
    if (down.size > 1) return;
    const menu = e.button === 2 || (e.ctrlKey && /Mac/.test(navigator.platform));
    press = { ...at, id: e.pointerId, button: e.button, drag, slip: slipOf(e), moving: false, menu };
    if (!touch) return;
    resting = setTimeout(() => {
      end();
      input.menu(at);
    }, REST);
  });
  canvas.addEventListener("pointermove", (e) => {
    const at = { x: e.clientX, y: e.clientY };
    const was = down.get(e.pointerId);
    if (!was) {
      if (e.pointerType !== "touch") input.hover(at);
      return;
    }
    const before = [...down.values()];
    if (press && !press.moving) {
      if (apart(at, press) < press.slip) return;
      clearTimeout(resting);
      press.moving = true;
      canvas.dataset.drag = press.drag;
    } else if (press) {
      const [x, y] = [at.x - was.x, at.y - was.y];
      input.act(dragAction(press.drag, x, y, canvas.clientHeight, press), false, false);
    }
    down.set(e.pointerId, at);
    if (before.length === 2) {
      for (const action of pinchActions(before, [...down.values()])) input.act(action, false, false);
    }
  });
  canvas.addEventListener("pointerup", (e) => {
    if (!down.delete(e.pointerId)) return;
    if (press?.id === e.pointerId && !press.moving) {
      const { x, y, menu, button, slip } = press;
      const twice = !!clicked && e.timeStamp - clicked.time < TWICE && apart(clicked, press) < 2 * slip;
      if (menu) input.menu({ x, y });
      else if (button === 0) {
        input.click({ x, y }, twice);
        clicked = twice ? null : { x, y, time: e.timeStamp };
      }
    }
    end();
  });
  canvas.addEventListener("pointercancel", (e) => {
    down.delete(e.pointerId);
    end();
  });
  canvas.addEventListener("pointerleave", () => input.hover(null));

  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 1) return;
    e.preventDefault();
    canvas.focus({ preventScroll: true });
  });
  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (!down.size && e.button !== 2 && e.pointerType !== "touch") input.menu(null);
  });

  return { fingers: () => down.size > 0 };
}

export function wireStage(canvas: HTMLCanvasElement, input: StageInput) {
  const pointer = wirePointer(canvas, input);
  const held = new KeyHold(new Hold((action, step) => input.free() && input.act(action, true, step)));
  canvas.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.isComposing || !input.free()) return;
    const action = keyAction(e);
    if (held.down(e.code, action, modifierOf(e), e.repeat)) {
      e.preventDefault();
      return;
    }
    if (!action) return;
    e.preventDefault();
    if (!e.repeat) input.act(action, true, true);
  });
  canvas.addEventListener("keyup", (e) => held.up(e.code, e.key));
  const letGo = () => held.clear();
  canvas.addEventListener("blur", letGo);
  window.addEventListener("blur", letGo);
  document.addEventListener("visibilitychange", letGo);

  const notch = wheelSense();
  let pinching = false;
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      if (!input.free() || (pinching && e.ctrlKey)) return;
      const action = wheelAction(
        e,
        input.scrollUse(),
        notch(e, e.timeStamp, window.devicePixelRatio),
        canvas.clientHeight || 1,
      );
      if (action) input.act(action, false, action.kind === "zoom" && !!action.notch);
    },
    { passive: false },
  );

  let scale = 1;
  canvas.addEventListener("gesturestart", (e) => {
    e.preventDefault();
    [pinching, scale] = [true, 1];
  });
  canvas.addEventListener("gesturechange", (e) => {
    e.preventDefault();
    const g = e as GestureLike;
    if (input.free() && g.scale > 0 && !pointer.fingers())
      input.act({ kind: "zoom", factor: g.scale / scale, at: { x: g.clientX, y: g.clientY } }, false, false);
    scale = g.scale;
  });
  canvas.addEventListener("gestureend", (e) => {
    e.preventDefault();
    pinching = false;
  });
}
