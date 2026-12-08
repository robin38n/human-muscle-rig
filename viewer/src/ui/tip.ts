import type { Action } from "svelte/action";
import type { Box } from "./beside";

/**
 * The hint of a control: its name in words where it shows none of its own (an icon, a field without a label), a note
 * that says more, or both. The name is the control's `aria-label` already; the note becomes its description.
 */
export type Tip = string | { name?: string; note?: string } | null | undefined;

const GAP = 6; // from the control
const EDGE = 8; // kept from the window's edges

/**
 * Where a hint goes: centred above its control, below it where the window's top is too near, inside the window from
 * side to side. Where neither above nor below has room (a very short window), the side with more, kept in the window.
 */
export function placeTip(
  control: Box,
  size: { width: number; height: number },
  view: { width: number; height: number },
): { left: number; top: number; above: boolean } {
  const up = control.top - GAP - size.height;
  const down = control.bottom + GAP;
  const fits = { above: up >= EDGE, below: down + size.height <= view.height - EDGE };
  const above = fits.above || (!fits.below && control.top > view.height - control.bottom);
  let top = above ? up : down;
  if (!fits.above && !fits.below) top = Math.max(EDGE, Math.min(top, view.height - EDGE - size.height));
  const centred = (control.left + control.right) / 2 - size.width / 2;
  return { left: Math.max(EDGE, Math.min(centred, view.width - EDGE - size.width)), top, above };
}

/** A hint as its name and note, either missing where empty. */
export function tipParts(tip: Tip): { name?: string; note?: string } {
  const { name, note } = typeof tip === "string" ? { name: tip } : (tip ?? {});
  return { ...(name && { name }), ...(note && { note }) };
}

// One hint shows at a time, in a box of its own in the top layer (a popover), so that it is over a dialog and over the
// stage in full screen too. Shown by the pointer or by focus that the keyboard moved (Tab, the arrows, a letter in a
// tree), not by focus that a dialog opening or closing sets.
interface Entry {
  tip: Tip;
  target: HTMLElement; // what takes focus and is described: the control, or the box or field a label holds
  note: HTMLElement | null;
}
const entries = new Map<HTMLElement, Entry>();
let box: HTMLElement | null = null;
let notes: HTMLElement | null = null;
let count = 0;
let shown: { node: HTMLElement; by: "pointer" | "focus" } | null = null;
let zone: Box[] = []; // where the pointer keeps a hint it brought: its control, the hint, the gap between them
let focused: HTMLElement | null = null; // the control whose hint the keyboard brought, while it keeps focus
let pressed: HTMLElement | null = null; // pressed by the pointer: no hint until the pointer comes back onto it
let quiet = false; // after Escape: none until the pointer moves onto a control or focus moves
let stepped = false; // the last key moved focus
const REST = 500; // ms the pointer rests on a control before its hint shows: passing over a control brings none
let resting: { node: HTMLElement; timer: ReturnType<typeof setTimeout> } | null = null;

const STEPS = new Set(["Tab", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"]);
const FOCUSABLE = "button, input, select, textarea, [tabindex], [role]";
const inside = (b: Box, x: number, y: number) => x >= b.left && x <= b.right && y >= b.top && y <= b.bottom;
const expanded = (node: HTMLElement) =>
  node.getAttribute("aria-expanded") === "true" || entries.get(node)?.target.getAttribute("aria-expanded") === "true";

function show(node: HTMLElement, by: "pointer" | "focus") {
  const { name, note } = tipParts(entries.get(node)?.tip);
  if ((!name && !note) || quiet || expanded(node)) return hide();
  if (!box) {
    box = document.createElement("div");
    box.className = "tip";
    box.popover = "manual";
    box.setAttribute("aria-hidden", "true");
    box.append(document.createElement("span"), document.createElement("small"));
  }
  const [nameLine, noteLine] = box.children as unknown as [HTMLElement, HTMLElement];
  nameLine.textContent = name ?? "";
  nameLine.hidden = !name;
  noteLine.textContent = note ?? "";
  noteLine.hidden = !note;
  // where the pointer can rest on it: in the dialog it is in, in the stage in full screen, else in the page
  const full = document.fullscreenElement;
  const host = node.closest("dialog") ?? (full?.contains(node) ? full : document.body);
  if (box.parentElement !== host) host.append(box);
  if (box.matches(":popover-open")) box.hidePopover();
  box.showPopover(); // last into the top layer, so over what is there
  shown = { node, by };
  place();
}

function place() {
  if (!shown || !box) return;
  const control = shown.node.getBoundingClientRect();
  box.style.left = "0px";
  box.style.top = "0px";
  const size = { width: box.offsetWidth, height: box.offsetHeight };
  const view = { width: document.documentElement.clientWidth, height: document.documentElement.clientHeight };
  const at = placeTip(control, size, view);
  box.style.left = `${at.left}px`;
  box.style.top = `${at.top}px`;
  const tip = { left: at.left, top: at.top, right: at.left + size.width, bottom: at.top + size.height };
  const gap = at.above ? { top: tip.bottom, bottom: control.top } : { top: control.bottom, bottom: tip.top };
  zone = [control, tip, { left: Math.max(control.left, tip.left), right: Math.min(control.right, tip.right), ...gap }];
}

function hide() {
  if (!shown) return;
  shown = null;
  zone = [];
  if (box?.matches(":popover-open")) box.hidePopover();
}

// The pointer's hint waits; none shows where its control has gone from under the pointer by then (a list scrolled).
function rest(node: HTMLElement) {
  unrest();
  const timer = setTimeout(() => {
    resting = null;
    if (node.matches(":hover")) show(node, "pointer");
  }, REST);
  resting = { node, timer };
}

function unrest() {
  if (resting) clearTimeout(resting.timer);
  resting = null;
}

// the pointer's hint gone, the keyboard's comes back where its control still has focus
function back() {
  hide();
  if (focused && !quiet) show(focused, "focus");
}

function key(e: KeyboardEvent) {
  if (e.key === "Escape" && shown) {
    // the hint goes, focus stays, and nothing behind it closes
    hide();
    quiet = true;
    e.preventDefault();
    e.stopImmediatePropagation();
    return;
  }
  const letter =
    e.key.length === 1 && e.key !== " " && e.target instanceof Element && !!e.target.closest('[role="tree"]');
  stepped = STEPS.has(e.key) || letter;
  if ((e.key === "Enter" || e.key === " ") && shown?.node.contains(e.target as Node)) {
    focused = null; // used: it said what it had to
    hide();
  }
}

function press(e: PointerEvent) {
  stepped = false;
  for (const node of [shown?.node, resting?.node]) if (node?.contains(e.target as Node)) pressed = node;
  unrest();
  if (!shown) return;
  focused = null;
  hide();
}

function move(e: PointerEvent) {
  if (shown?.by === "pointer" && !zone.some((b) => inside(b, e.clientX, e.clientY))) back();
}

let listening = false;
function listen() {
  if (listening) return;
  listening = true;
  window.addEventListener("keydown", key, true); // before anything else that takes Escape
  window.addEventListener("pointerdown", press, true);
  window.addEventListener("pointermove", move);
  window.addEventListener("scroll", () => (shown?.by === "pointer" ? back() : place()), true);
  window.addEventListener("resize", hide);
  window.addEventListener("blur", hide);
  document.addEventListener("pointerout", (e) => !e.relatedTarget && shown?.by === "pointer" && back()); // out of the window
}

const ids = (el: HTMLElement) => (el.getAttribute("aria-describedby") ?? "").split(/\s+/).filter(Boolean);
function setIds(el: HTMLElement, list: string[]) {
  if (list.length) el.setAttribute("aria-describedby", list.join(" "));
  else el.removeAttribute("aria-describedby");
}

// the note as the control's description, in a hidden list of notes in the page
function describe(entry: Entry) {
  const { note } = tipParts(entry.tip);
  if (!note) {
    if (entry.note) {
      setIds(
        entry.target,
        ids(entry.target).filter((id) => id !== entry.note!.id),
      );
      entry.note.remove();
      entry.note = null;
    }
    return;
  }
  if (!entry.note) {
    if (!notes) {
      notes = document.body.appendChild(document.createElement("div"));
      notes.hidden = true;
    }
    entry.note = notes.appendChild(document.createElement("span"));
    entry.note.id = `tip-${++count}`;
  }
  entry.note.textContent = note;
  if (!ids(entry.target).includes(entry.note.id)) setIds(entry.target, [...ids(entry.target), entry.note.id]);
}

/**
 * Svelte action that gives a control its hint (`Tip`), in the look of the labels beside the rail: shown once the
 * pointer has rested on the control (`REST`) and at once where the keyboard brings focus to it, kept while the pointer
 * is on the hint, gone with Escape without moving focus or closing what is behind it (WCAG 1.4.13). On a label, its box
 * or field is the control.
 */
export const tip: Action<HTMLElement, Tip> = (node, initial) => {
  listen();
  const target = node.matches(FOCUSABLE)
    ? node
    : (node.querySelector<HTMLElement>("button, input, select, textarea") ?? node);
  const entry: Entry = { tip: initial, target, note: null };
  entries.set(node, entry);
  describe(entry);

  const enter = (e: PointerEvent) => {
    if (e.pointerType === "touch") return;
    quiet = false;
    if (pressed !== node) rest(node);
  };
  const leave = () => {
    if (resting?.node === node) unrest();
    if (pressed === node) pressed = null;
  };
  const focusIn = (e: FocusEvent) => {
    if (!stepped || !(e.target instanceof Element) || !e.target.matches(":focus-visible")) return;
    quiet = false;
    focused = node;
    show(node, "focus");
  };
  const focusOut = (e: FocusEvent) => {
    if (e.relatedTarget instanceof Node && node.contains(e.relatedTarget)) return; // from a label to its box
    if (focused === node) focused = null;
    if (shown?.node === node && shown.by === "focus") hide();
  };
  const on: [string, EventListener][] = [
    ["pointerenter", enter as EventListener],
    ["pointerleave", leave],
    ["focusin", focusIn as EventListener],
    ["focusout", focusOut as EventListener],
  ];
  for (const [type, run] of on) node.addEventListener(type, run);
  return {
    update(next) {
      entry.tip = next;
      describe(entry);
      if (shown?.node === node) show(node, shown.by);
    },
    destroy() {
      for (const [type, run] of on) node.removeEventListener(type, run);
      entry.tip = null;
      describe(entry);
      entries.delete(node);
      if (focused === node) focused = null;
      if (pressed === node) pressed = null;
      if (resting?.node === node) unrest();
      if (shown?.node === node) hide();
    },
  };
};
