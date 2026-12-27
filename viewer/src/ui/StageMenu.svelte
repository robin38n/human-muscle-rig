<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import Eye from "@lucide/svelte/icons/eye";
  import EyeOff from "@lucide/svelte/icons/eye-off";
  import Focus from "@lucide/svelte/icons/focus";
  import Highlighter from "@lucide/svelte/icons/highlighter";
  import ListRestart from "@lucide/svelte/icons/list-restart";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import ScanSearch from "@lucide/svelte/icons/scan-search";
  import ZoomIn from "@lucide/svelte/icons/zoom-in";
  import { type Component, tick } from "svelte";
  import type { Action } from "svelte/action";
  import { type Key, t } from "../i18n";
  import { structureName } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { placeMenu } from "./beside";
  import { phone } from "./phone.svelte";
  import { onMac } from "./stagekeys";

  // What can be done with a structure, the same wherever it is named (Viewer.asked): under the pointer, by the right button,
  // a finger that rests or a key, on a row of Anatomy and on a chip; beside the figure, with the view. The APG's menu: the
  // arrows go along it, Escape, Tab and a press outside close it, and focus goes back to where it was asked for.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const asked = $derived(viewer.asked);
  const cells = $derived(asked?.cells ?? []);
  const named = $derived(cells.length ? viewer.figure.named(cells[0]) : null);
  const latin = $derived(cells.every((c) => viewer.figure.named(c)?.names.la === named?.names.la) && named?.names.la);
  const shift = onMac() ? "⇧" : "Shift ";

  interface Item {
    label: Key;
    icon: Component<{ size?: number; strokeWidth?: number }>;
    /** How else it is done: a key, which does it here too, or what the pointer does. */
    hint?: string;
    /** Why it cannot be done now. */
    off?: string | null;
    run: () => void;
  }
  const items = $derived.by((): Item[] => {
    const lite = viewer.solidOnly ? t(lang, viewer.compare ? "notInCompare" : "notOnLite") : null;
    const byName = !!asked?.from; // not pointed at, where a click and a double-click do it too
    const lit = cells.every((cell) => viewer.highlight.has(cell));
    const hidden = !lite && cells.every((cell) => viewer.hidden.has(cell));
    const gone = hidden ? t(lang, "takenAway") : null;
    const alone = lit && viewer.mode === "isolate" ? t(lang, "isolated") : null;
    const about: Item[] = !cells.length
      ? [
          { label: "fit", icon: ScanSearch, hint: "F", run: () => viewer.navigate({ kind: "frame" }) },
          { label: "resetView", icon: RotateCcw, hint: "0", run: () => viewer.resetView() },
          { label: "resetAll", icon: ListRestart, hint: "R", run: () => viewer.resetAll() },
        ]
      : [
          {
            label: lit ? "unhighlightIt" : "highlightIt",
            icon: Highlighter,
            hint: byName ? undefined : t(lang, "aClick"),
            run: () => viewer.toggleHighlight(cells),
          },
          {
            label: "comeToIt",
            icon: ZoomIn,
            hint: byName ? undefined : t(lang, "twoClicks"),
            off: gone,
            run: () => viewer.comeTo(cells, byName),
          },
          hidden
            ? { label: "showIt", icon: Eye, run: () => viewer.showAgain(cells) }
            : { label: "hideIt", icon: EyeOff, hint: "H", off: lite, run: () => viewer.hide(cells) },
          {
            label: "isolateIt",
            icon: Focus,
            hint: "I",
            off: lite ?? gone ?? alone,
            run: () => viewer.isolate(cells),
          },
        ];
    const all: Item = { label: "showAll", icon: Eye, hint: `${shift}H`, run: () => viewer.showAll() };
    return (viewer.hidden.size || viewer.mode === "isolate") && !lite ? [...about, all] : about;
  });

  // closed, once `run` shows: what it was asked for on may be gone by then; after the mouse the keys are the figure's
  async function close(run?: () => void, byMouse = false) {
    const from = asked?.from;
    run?.(); // while it is known what it was asked for
    viewer.asked = null;
    await tick();
    (from?.isConnected && !byMouse ? from : viewer.canvas).focus({ preventScroll: true });
  }
  // the control that opens it, and by a second press closes it
  const opener = () => (asked?.from?.ariaHasPopup ? asked.from : null);

  // in the top layer, as the panel lies over the stage: inside the stage, or the page where the panel asks for it; the
  // first item has focus
  const menu: Action<HTMLElement, NonNullable<Viewer["asked"]>> = (node, initial) => {
    const buttons = () => [...node.querySelectorAll<HTMLElement>('[role="menuitem"]')];
    const place = ({ x, y, from }: typeof initial) => {
      const { clientWidth, clientHeight } = document.documentElement;
      const page = { left: 0, top: 0, right: clientWidth, bottom: clientHeight };
      const { left, top } = placeMenu(
        opener()?.getBoundingClientRect() ?? { left: x, top: y, right: x, bottom: y },
        !from || from === viewer.canvas || phone.on ? viewer.canvas.getBoundingClientRect() : page,
        { width: node.offsetWidth, height: node.offsetHeight },
      );
      node.style.left = `${left}px`;
      node.style.top = `${top}px`;
      buttons()[0]?.focus({ preventScroll: true });
    };
    const key = (e: KeyboardEvent) => {
      const list = buttons();
      const i = list.indexOf(document.activeElement as HTMLElement);
      const to: Record<string, number> = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: list.length - 1 };
      if (e.key in to) list[(to[e.key] + list.length) % list.length].focus();
      else if (e.key === "Escape" || e.key === "Tab") void close();
      else {
        const pressed = `${e.shiftKey ? shift : ""}${e.key.toUpperCase()}`;
        const item = e.ctrlKey || e.metaKey || e.altKey ? null : items.find(({ hint }) => hint === pressed);
        if (!item) return;
        if (!item.off) void close(item.run);
      }
      e.preventDefault();
      e.stopPropagation();
    };
    const outside = (e: Event) => {
      const at = e.target as Node;
      if (node.contains(at) || (e instanceof PointerEvent && opener()?.contains(at))) return;
      viewer.asked = null;
      // a press on the figure that closes the menu does no more than that; the right button asks for another one
      if (e instanceof PointerEvent && e.button === 0 && e.target === viewer.canvas) e.stopPropagation();
    };
    const gone = () => (viewer.asked = null);
    node.addEventListener("keydown", key);
    window.addEventListener("pointerdown", outside, true);
    window.addEventListener("wheel", outside, true);
    window.addEventListener("resize", gone);
    window.addEventListener("blur", gone);
    node.showPopover();
    place(initial);
    return {
      update: place,
      destroy() {
        window.removeEventListener("pointerdown", outside, true);
        window.removeEventListener("wheel", outside, true);
        window.removeEventListener("resize", gone);
        window.removeEventListener("blur", gone);
      },
    };
  };
</script>

{#if asked}
  {const title = $derived(asked.name ?? (named ? structureName(named, lang) : t(lang, "viewMenu")))}
  <div
    class="stage-menu float"
    popover="manual"
    role="menu"
    tabindex="-1"
    aria-label={title}
    oncontextmenu={(e) => e.preventDefault()}
    {@attach fromAction(menu, () => asked)}
  >
    <p class="menu-title" aria-hidden="true">
      {title}
      {#if latin && !title.toLowerCase().startsWith(latin.toLowerCase())}
        <small lang="la">{latin}</small>
      {/if}
    </p>
    {#each items as item (item.label)}
      <button
        role="menuitem"
        tabindex="-1"
        aria-disabled={!!item.off || undefined}
        onclick={(e) => !item.off && close(item.run, e.detail > 0 && !phone.on)}
      >
        <item.icon size={15} strokeWidth={1.75} />
        <span>
          {t(lang, item.label)}{#if item.off}<small>{item.off}</small>{/if}
        </span>
        {#if item.hint && !phone.on}<kbd aria-hidden="true">{item.hint}</kbd>{/if}
      </button>
    {/each}
  </div>
{/if}
