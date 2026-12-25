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

/** A place on the page, in client coordinates. */
interface Place {
  x: number;
  y: number;
}

/** What the stage's pointer, keys and wheel ask of the viewer. */
export interface StageInput {
  /**
   * Move the camera; `byKey` for a key (the live region tells it), else the pointer. `step`: a move of its own, which the
   * view may glide to; else one of many that make a movement, which it follows at once.
   */
  act(action: CameraAction, byKey: boolean, step: boolean): void;
  scrollUse(): ScrollUse;
  /** False while a handle is dragged: the camera stays. */
  free(): boolean;
  /** The first button or a finger pressed and let go in one place; `twice`: the second time at once. */
  click(at: Place, twice: boolean): void;
  /** What can be done with what is there is asked for: the right button, a finger that rests, or a key (no place). */
  menu(at: Place | null): void;
  /** The pointer is over the stage with nothing pressed, or no longer (null). */
  hover(at: Place | null): void;
}

// The modifier a camera key moves on with: Shift, by which an arrow moves the picture instead of turning the figure.
const modifierOf = (e: KeyboardEvent) => (e.key.startsWith("Arrow") && e.shiftKey ? "Shift" : null);

// Safari's pinch: non-standard gesture events with a scale since the gesture began.
interface GestureLike extends UIEvent {
  scale: number;
  clientX: number;
  clientY: number;
}

/** Pixels a press may move and still be a click: a finger is less exact than a mouse. */
export const slipOf = ({ pointerType }: PointerEvent) => (pointerType === "touch" ? 10 : 5);
const TWICE = 400; // ms within which a second click makes a double click
const REST = 500; // ms a finger rests on the stage before it asks for the menu

/**
 * The pointer on the canvas. A press let go where it began is a click; one that moves away drags the picture
 * (`dragOf`), from there on, so that a click never turns the figure by a little. Two fingers move and zoom it, and what
 * one of them does after the other was lifted counts no more. The canvas is told what is dragged (`data-drag`).
 */
function wirePointer(canvas: HTMLCanvasElement, input: StageInput) {
  const down = new Map<number, Place>(); // the pointers pressed, where each is
  let press: (Place & { id: number; button: number; drag: Drag; slip: number; moving: boolean; menu: boolean }) | null =
    null;
  let clicked: (Place & { time: number }) | null = null; // the last click, until a second one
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
    // a Mac's right click is one with Ctrl too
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

  // the middle button would scroll the page by itself, and preventing that keeps the stage from its focus
  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 1) return;
    e.preventDefault();
    canvas.focus({ preventScroll: true });
  });
  // the browser's own menu never opens here; one asked for by a key has neither the right button, nor a finger that may
  // just have been lifted, nor a press behind it
  canvas.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    if (!down.size && e.button !== 2 && e.pointerType !== "touch") input.menu(null);
  });

  return { fingers: () => down.size > 0 };
}

/**
 * The pointer, the camera's keys, the wheel and Safari's pinch on the canvas. Keys act only while the canvas has focus and
 * are prevented only where handled, so other handlers on it see the rest; orbit, pan and zoom move on while their key is
 * held (./hold.ts). Wheel and gestures are always prevented on the canvas, which stops page zoom and the back swipe
 * there and nowhere else.
 */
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
    if (!e.repeat) input.act(action, true, true); // held, "F" would lead out and back in again and again
  });
  canvas.addEventListener("keyup", (e) => held.up(e.code, e.key));
  const letGo = () => held.clear();
  canvas.addEventListener("blur", letGo);
  window.addEventListener("blur", letGo);
  document.addEventListener("visibilitychange", letGo);

  const notch = wheelSense();
  let pinching = false; // Safari is pinching: its wheel events with Ctrl would count twice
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

  // Safari sends gesture events for fingers on a touch screen too, which the pointer has already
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
