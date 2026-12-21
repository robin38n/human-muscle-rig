import { Hold, KeyHold } from "./hold";
import { type CameraAction, type ScrollUse, keyAction, wheelAction, wheelSense } from "./navigate";

/** What the stage's keys and wheel ask of the viewer. */
interface StageInput {
  /** Move the camera; `byKey` for a key (the live region tells it), else the pointer. */
  act(action: CameraAction, byKey: boolean): void;
  scrollUse(): ScrollUse;
  /** False while a handle is dragged: the camera stays. */
  free(): boolean;
}

// The modifier an arrow moves the camera with (Shift orbits, Option or Alt pans); zoom keys need none.
const modifierOf = (e: KeyboardEvent) => (!e.key.startsWith("Arrow") ? null : e.shiftKey ? "Shift" : "Alt");

// Safari's pinch: non-standard gesture events with a scale since the gesture began.
interface GestureLike extends UIEvent {
  scale: number;
  clientX: number;
  clientY: number;
}

/**
 * The camera's keys, wheel and Safari's pinch on the canvas. Keys act only while the canvas has focus and are
 * prevented only where handled, so other handlers on it see the rest; orbit, pan and zoom move on while their key is
 * held (./hold.ts). Wheel and gestures are always prevented on the canvas, which stops page zoom and the back swipe
 * there and nowhere else.
 */
export function wireStage(canvas: HTMLCanvasElement, input: StageInput) {
  const held = new KeyHold(new Hold((action) => input.free() && input.act(action, true)));
  canvas.addEventListener("keydown", (e) => {
    if (e.defaultPrevented || e.isComposing || !input.free()) return;
    const action = keyAction(e);
    if (held.down(e.code, action, modifierOf(e), e.repeat)) {
      e.preventDefault();
      return;
    }
    if (!action) return;
    e.preventDefault();
    input.act(action, true);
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
      const action = wheelAction(e, input.scrollUse(), notch(e, e.timeStamp), canvas.clientHeight || 1);
      if (action) input.act(action, false);
    },
    { passive: false },
  );

  // Safari sends gesture events for fingers on a touch screen too, which the orbit controls follow by their pointers
  const fingers = new Set<number>();
  canvas.addEventListener("pointerdown", (e) => e.pointerType === "touch" && fingers.add(e.pointerId));
  for (const end of ["pointerup", "pointercancel"] as const)
    canvas.addEventListener(end, (e) => fingers.delete(e.pointerId));

  let scale = 1;
  canvas.addEventListener("gesturestart", (e) => {
    e.preventDefault();
    [pinching, scale] = [true, 1];
  });
  canvas.addEventListener("gesturechange", (e) => {
    e.preventDefault();
    const g = e as GestureLike;
    if (input.free() && g.scale > 0 && !fingers.size)
      input.act({ kind: "zoom", factor: g.scale / scale, at: { x: g.clientX, y: g.clientY } }, false);
    scale = g.scale;
  });
  canvas.addEventListener("gestureend", (e) => {
    e.preventDefault();
    pinching = false;
  });
}
