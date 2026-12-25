import * as THREE from "three";
import type { Key } from "../i18n";
import type { Model } from "./model";

// Camera steps of the stage keys and the View menu (3.8 research, section 3).
export const ORBIT_STEP = THREE.MathUtils.degToRad(15); // 24 presses a circle
export const ZOOM_STEP = 1.25; // a quarter closer per press
export const PAN_STEP = 0.05; // of the figure's size, at most of the height in view
export const NEAREST = 0.25; // metres from the camera to what it turns about
export const FARTHEST = 12;

export type Preset = "front" | "back" | "left" | "right" | "top" | "bottom";
export type ScrollUse = "turn" | "zoom";

/**
 * A move of the camera. Directions are the camera's: orbit `left` takes it round the figure to its left (the figure
 * seems to turn right), `up` higher; pan moves it in its picture plane. Zoom `factor` above 1 comes closer, towards
 * the client point `at` when given; `notch`: by a mouse wheel, whose steps the view smooths. `side` looks from a side
 * by azimuth and elevation in degrees, as `setView` has them; `preset` from one that has a name. `previous`: back to the
 * view before the last move by hand.
 */
export type CameraAction =
  | { kind: "orbit"; left: number; up: number }
  | { kind: "pan"; right: number; up: number; unit: "step" | "pixel" }
  | { kind: "zoom"; factor: number; at?: { x: number; y: number }; notch?: boolean }
  | { kind: "preset"; preset: Preset }
  | { kind: "side"; azimuth: number; elevation: number }
  | { kind: "reset" }
  | { kind: "frame" }
  | { kind: "previous" };

/** Where a preset looks from: the camera's direction from the figure (azimuth 0 = its front on +Z, 90 = its left). */
export const PRESETS: Record<Preset, { azimuth: number; elevation: number }> = {
  front: { azimuth: 0, elevation: 0 },
  back: { azimuth: 180, elevation: 0 },
  left: { azimuth: 90, elevation: 0 },
  right: { azimuth: -90, elevation: 0 },
  top: { azimuth: 0, elevation: 90 },
  bottom: { azimuth: 0, elevation: -90 },
};

/** A row of the camera's keys: what it does, its keys (each a combination as `aria-keyshortcuts` writes it). */
export interface CameraKey {
  id: string;
  label: Key;
  keys: string[];
  action: CameraAction;
}

const orbit = (left: number, up: number): CameraAction => ({
  kind: "orbit",
  left: left * ORBIT_STEP,
  up: up * ORBIT_STEP,
});
const pan = (right: number, up: number): CameraAction => ({ kind: "pan", right, up, unit: "step" });
const preset = (p: Preset): CameraAction => ({ kind: "preset", preset: p });

/** The stage's camera keys, for the View menu and the help dialog. They act only while the stage has focus. */
export const CAMERA_KEYS: readonly CameraKey[] = [
  { id: "orbit-left", label: "orbitLeft", keys: ["Shift+ArrowLeft"], action: orbit(1, 0) },
  { id: "orbit-right", label: "orbitRight", keys: ["Shift+ArrowRight"], action: orbit(-1, 0) },
  { id: "orbit-up", label: "orbitUp", keys: ["Shift+ArrowUp"], action: orbit(0, 1) },
  { id: "orbit-down", label: "orbitDown", keys: ["Shift+ArrowDown"], action: orbit(0, -1) },
  { id: "pan-left", label: "panLeft", keys: ["Alt+ArrowLeft"], action: pan(-1, 0) },
  { id: "pan-right", label: "panRight", keys: ["Alt+ArrowRight"], action: pan(1, 0) },
  { id: "pan-up", label: "panUp", keys: ["Alt+ArrowUp"], action: pan(0, 1) },
  { id: "pan-down", label: "panDown", keys: ["Alt+ArrowDown"], action: pan(0, -1) },
  { id: "zoom-in", label: "zoomIn", keys: ["+", "="], action: { kind: "zoom", factor: ZOOM_STEP } },
  { id: "zoom-out", label: "zoomOut", keys: ["-"], action: { kind: "zoom", factor: 1 / ZOOM_STEP } },
  { id: "front", label: "viewFront", keys: ["1"], action: preset("front") },
  { id: "back", label: "viewBack", keys: ["2"], action: preset("back") },
  { id: "left", label: "viewLeft", keys: ["3"], action: preset("left") },
  { id: "right", label: "viewRight", keys: ["4"], action: preset("right") },
  { id: "top", label: "viewTop", keys: ["5"], action: preset("top") },
  { id: "bottom", label: "viewBottom", keys: ["6"], action: preset("bottom") },
  { id: "reset", label: "resetView", keys: ["0"], action: { kind: "reset" } },
  { id: "frame", label: "frameView", keys: ["F"], action: { kind: "frame" } },
  { id: "previous", label: "previousView", keys: ["Shift+Z"], action: { kind: "previous" } },
];

const SYMBOLS: Record<string, string> = { ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓", "-": "−" };

/** A key combination as shown: "⇧←" on a Mac, "Shift+←" elsewhere. */
export function keyText(combo: string, mac: boolean): string {
  const parts = combo === "+" ? ["+"] : combo.split("+");
  const shown = parts.map((p) => {
    if (p === "Shift") return mac ? "⇧" : "Shift";
    if (p === "Alt") return mac ? "⌥" : "Alt";
    return SYMBOLS[p] ?? p;
  });
  return shown.join(mac ? "" : "+");
}

/** The combinations for `aria-keyshortcuts`, where "+" is "Plus". */
export function ariaKeys(keys: string[]): string {
  return keys.map((k) => (k === "+" ? "Plus" : k)).join(" ");
}

export interface KeyLike {
  key: string;
  shiftKey: boolean;
  altKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
}

const BY_KEY = new Map(CAMERA_KEYS.flatMap(({ keys, action }) => keys.map((combo) => [combo, action] as const)));

/**
 * The camera's move for a key on the stage, or null for a key it leaves to others: plain arrows and every key with
 * Ctrl or Cmd (Spaces, browser history and page zoom stay the system's).
 */
export function keyAction(e: KeyLike): CameraAction | null {
  if (e.ctrlKey || e.metaKey) return null;
  const arrow = e.key.startsWith("Arrow");
  // plain arrows step poses and both modifiers mean nothing; Option with a letter or digit types another character
  if (arrow ? e.shiftKey === e.altKey : e.altKey) return null;
  if (arrow) return BY_KEY.get((e.shiftKey ? "Shift+" : "Alt+") + e.key) ?? null;
  const key = e.key.toUpperCase();
  return (e.shiftKey && BY_KEY.get(`Shift+${key}`)) || (BY_KEY.get(key) ?? null); // "+" takes Shift on many keyboards
}

export interface WheelLike {
  deltaX: number;
  deltaY: number;
  deltaMode: number;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  clientX: number;
  clientY: number;
}

/** What a drag on the stage does with the picture. */
export type Drag = "orbit" | "pan" | "zoom";

/**
 * What a drag does, by its mouse button and the keys held as it begins. The first button, or a finger, turns the figure;
 * with Shift it moves the picture and with Ctrl or Cmd it zooms, as viewers of medical images have it. The middle button
 * moves the picture, as in CAD, and so does the right one.
 */
export function dragOf(button: number, { shiftKey, ctrlKey, metaKey }: Omit<KeyLike, "key" | "altKey">): Drag | null {
  if (button === 1 || button === 2) return "pan";
  if (button !== 0) return null;
  return shiftKey ? "pan" : ctrlKey || metaKey ? "zoom" : "orbit";
}

const DRAG_ZOOM = 0.006; // a drag up or down by 115 px doubles or halves
const TURN_HEIGHT = 800; // pixels: on a lower canvas, as over a phone's sheet, a swipe turns as far as on one this high

/**
 * The camera's move for a drag by `x` and `y` pixels on a canvas `height` pixels high: a turn round the figure over the
 * canvas's height, the picture under the pointer, or a zoom at `from`, where the drag began, closer as it goes up.
 */
export function dragAction(
  drag: Drag,
  x: number,
  y: number,
  height: number,
  from: { x: number; y: number },
): CameraAction {
  if (drag === "pan") return { kind: "pan", right: -x, up: y, unit: "pixel" };
  if (drag === "zoom") return { kind: "zoom", factor: Math.exp(-y * DRAG_ZOOM), at: from };
  const k = (2 * Math.PI) / Math.max(height, TURN_HEIGHT);
  return { kind: "orbit", left: x * k, up: y * k };
}

/** The camera's moves for two fingers that were at `was` and are at `now`: the picture goes with them. */
export function pinchActions(was: { x: number; y: number }[], now: { x: number; y: number }[]): CameraAction[] {
  const middle = ([a, b]: { x: number; y: number }[]) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const apart = ([a, b]: { x: number; y: number }[]) => Math.max(Math.hypot(a.x - b.x, a.y - b.y), 1);
  const [from, at] = [middle(was), middle(now)];
  return [
    { kind: "pan", right: from.x - at.x, up: at.y - from.y, unit: "pixel" },
    { kind: "zoom", factor: apart(now) / apart(was), at },
  ];
}

const LINE = 16; // pixels a line of wheel delta counts for, as three.js has it
const PINCH = 0.01; // a pinch's delta is about -100 ln(scale): this follows the fingers
const PINCH_MOST = 10; // per event, so that Ctrl and a mouse wheel's big notches do not jump
const SCROLL_ZOOM = 0.003; // two-finger scroll set to zoom, and a mouse wheel's lines: 50 px by a sixth
const NOTCH_ZOOM = 0.0125; // a wheel's pixels: a slow notch on a Mac, which is 4 of them, by a twentieth
const ZOOM_MOST = 0.15; // an event, by a sixth: a fast notch, or a whole one on Windows
const TURN = Math.PI; // radians a scroll over the canvas's height turns: a full turn over two heights
const TURN_MOST = 100;

const clamp = (v: number, most: number) => Math.max(-most, Math.min(most, v));

/** Wheel deltas in pixels, whatever unit the event gives them in. */
function wheelPixels(e: WheelLike, pageHeight: number): { x: number; y: number } {
  const unit = e.deltaMode === 1 ? LINE : e.deltaMode === 2 ? pageHeight : 1;
  return { x: e.deltaX * unit, y: e.deltaY * unit };
}

// Pixels of the screen that browsers make of the least notch on a Mac, and of a line of one on Windows (3 a notch).
const MAC_NOTCH = 4.000244140625;
const WINDOWS_LINE = 100 / 3;

/**
 * Whether a wheel event looks like a mouse wheel's notch: straight down or up, in lines or pages, a large whole step, or
 * one that on the screen, which has `ratio` pixels to each of the page's, is a whole number of a Mac's least notches or
 * of Windows' lines. A trackpad's steps are none of these: a whole 4 px is off a Mac's notch by more than is let pass.
 */
export function looksLikeNotch(e: WheelLike, ratio = 1): boolean {
  const lines = e.deltaMode !== 0; // asked first, or Firefox gives pixels
  const step = Math.abs(e.deltaY);
  if (e.deltaX || !step) return false;
  const whole = (unit: number) => {
    const count = (step * ratio) / unit;
    return Math.abs(count / Math.round(count) - 1) < 1e-5;
  };
  return lines || (Number.isInteger(step) && step >= 50) || whole(MAC_NOTCH) || whole(WINDOWS_LINE);
}

/**
 * Tells a mouse wheel from a trackpad by the first event of each burst (events less than `quiet` ms apart), and
 * keeps that for the burst: a trackpad's momentum can send large steps too, but never first.
 */
export function wheelSense(quiet = 250) {
  let last = -Infinity;
  let notch = false;
  return (e: WheelLike, now: number, ratio?: number): boolean => {
    if (now - last > quiet) notch = looksLikeNotch(e, ratio);
    last = now;
    return notch;
  };
}

/**
 * The camera's move for a wheel event on a canvas `height` pixels high. A pinch (wheel with Ctrl, as browsers send
 * it) and Ctrl or Cmd with the wheel zoom towards the pointer; Shift pans; a mouse wheel's notch zooms; else a
 * two-finger scroll turns, or zooms when the setting says so. The deltas carry the system's scroll direction, so
 * the figure follows the fingers as a drag does.
 */
export function wheelAction(e: WheelLike, use: ScrollUse, notch: boolean, height: number): CameraAction | null {
  const { x, y } = wheelPixels(e, height);
  const at = { x: e.clientX, y: e.clientY };
  if (e.ctrlKey || e.metaKey) return y ? { kind: "zoom", factor: Math.exp(-clamp(y, PINCH_MOST) * PINCH), at } : null;
  if (e.shiftKey) return x || y ? { kind: "pan", right: x, up: -y, unit: "pixel" } : null;
  if (notch || use === "zoom") {
    const by = clamp(y * (notch && !e.deltaMode ? NOTCH_ZOOM : SCROLL_ZOOM), ZOOM_MOST);
    return y ? { kind: "zoom", factor: Math.exp(-by), at, ...(notch && { notch }) } : null;
  }
  if (!x && !y) return null;
  const k = TURN / Math.max(height, TURN_HEIGHT);
  return { kind: "orbit", left: -clamp(x, TURN_MOST) * k, up: -clamp(y, TURN_MOST) * k };
}

/** What the live region says after a move made by key or the View menu: a text and the words it puts in. */
export interface ViewNote {
  text: Key;
  side?: Key;
  height?: Key;
}

const SIDES: Key[] = [
  "sideFront",
  "sideFrontLeft",
  "sideLeft",
  "sideBackLeft",
  "sideBack",
  "sideBackRight",
  "sideRight",
  "sideFrontRight",
];
/** Where the camera looks from, in words: one of eight sides, and above or below past 30° (azimuth as PRESETS). */
export function sideOf(azimuth: number, elevation: number): ViewNote {
  if (elevation > 75) return { text: "viewFromAbove" };
  if (elevation < -75) return { text: "viewFromBelow" };
  const i = (((Math.round(azimuth / 45) % 8) + 8) % 8) as number;
  const height = elevation > 30 ? "heightAbove" : elevation < -30 ? "heightBelow" : undefined;
  return { text: "viewFrom", side: SIDES[i], ...(height ? { height } : {}) };
}

/** The note for a move: the side a preset or an orbit ends on (by azimuth and elevation), else what was done. */
export function noteOf(action: CameraAction, view: { azimuth: number; elevation: number }, part = false): ViewNote {
  switch (action.kind) {
    case "preset":
    case "side":
    case "orbit":
    case "previous":
      return sideOf(view.azimuth, view.elevation);
    case "zoom":
      return { text: action.factor > 1 ? "zoomedIn" : "zoomedOut" };
    case "pan":
      return { text: "panned" };
    case "reset":
      return { text: "viewWasReset" };
    case "frame":
      return { text: part ? "framedPart" : "framedFigure" };
  }
}

const _v = new THREE.Vector3();

/**
 * Box around the posed surface of `cells` (palette cells, by the UV that carries them) on the visible layers;
 * empty when none of them is drawn.
 */
export function cellsBox(figure: Model, cells: ReadonlySet<number>, count: number): THREE.Box3 {
  const box = new THREE.Box3();
  if (!cells.size) return box;
  for (const layer of Object.values(figure.layers)) {
    if (!layer.visible) continue;
    const { mesh } = layer;
    const uv = mesh.geometry.attributes.uv;
    if (!uv) continue;
    for (let i = 0; i < uv.count; i++) {
      if (!cells.has(Math.min(count - 1, Math.floor(uv.getX(i) * count)))) continue;
      box.expandByPoint(mesh.localToWorld(mesh.getVertexPosition(i, _v)));
    }
  }
  return box;
}
