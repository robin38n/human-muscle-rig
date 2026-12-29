import type { Action } from "svelte/action";
import type { Box } from "./beside";

export type Tip = string | { name?: string; note?: string } | null | undefined;

const GAP = 6;
const EDGE = 8;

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

export function tipParts(tip: Tip): { name?: string; note?: string } {
  const { name, note } = typeof tip === "string" ? { name: tip } : (tip ?? {});
  return { ...(name && { name }), ...(note && { note }) };
}

interface Entry {
  tip: Tip;
  target: HTMLElement;
  note: HTMLElement | null;
}
const entries = new Map<HTMLElement, Entry>();
let box: HTMLElement | null = null;
let notes: HTMLElement | null = null;
let count = 0;
let shown: { node: HTMLElement; by: "pointer" | "focus" } | null = null;
let zone: Box[] = [];
let focused: HTMLElement | null = null;
let pressed: HTMLElement | null = null;
let quiet = false;
let stepped = false;
const REST = 500;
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
  const full = document.fullscreenElement;
  const host = node.closest("dialog") ?? (full?.contains(node) ? full : document.body);
  if (box.parentElement !== host) host.append(box);
  if (box.matches(":popover-open")) box.hidePopover();
  box.showPopover();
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

function back() {
  hide();
  if (focused && !quiet) show(focused, "focus");
}

function key(e: KeyboardEvent) {
  if (e.key === "Escape" && shown) {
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
    focused = null;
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
  window.addEventListener("keydown", key, true);
  window.addEventListener("pointerdown", press, true);
  window.addEventListener("pointermove", move);
  window.addEventListener("scroll", () => (shown?.by === "pointer" ? back() : place()), true);
  window.addEventListener("resize", hide);
  window.addEventListener("blur", hide);
  document.addEventListener("pointerout", (e) => !e.relatedTarget && shown?.by === "pointer" && back());
}

const ids = (el: HTMLElement) => (el.getAttribute("aria-describedby") ?? "").split(/\s+/).filter(Boolean);
function setIds(el: HTMLElement, list: string[]) {
  if (list.length) el.setAttribute("aria-describedby", list.join(" "));
  else el.removeAttribute("aria-describedby");
}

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
    if (e.relatedTarget instanceof Node && node.contains(e.relatedTarget)) return;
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
