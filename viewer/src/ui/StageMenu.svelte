<script lang="ts">
  import Eye from "@lucide/svelte/icons/eye";
  import EyeOff from "@lucide/svelte/icons/eye-off";
  import Focus from "@lucide/svelte/icons/focus";
  import Highlighter from "@lucide/svelte/icons/highlighter";
  import House from "@lucide/svelte/icons/house";
  import ScanSearch from "@lucide/svelte/icons/scan-search";
  import type { Component } from "svelte";
  import type { Action } from "svelte/action";
  import { type Key, t } from "../i18n";
  import { structureName } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";
  import { onMac } from "./stagekeys";

  // What can be done with what is under the pointer, asked for by the right button, a finger that rests or a key
  // (Viewer.asked): with a structure, or with the view beside the figure. The APG's menu: the arrows go along it, Escape,
  // Tab and a press outside close it, and focus goes back to the figure.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const asked = $derived(viewer.asked);
  const named = $derived(asked?.cell == null ? null : viewer.figure.named(asked.cell));
  const mac = onMac();

  interface Item {
    label: Key;
    icon: Component<{ size?: number; strokeWidth?: number }>;
    /** How else it is done: a key, or what the pointer does. */
    hint?: string;
    /** Why it cannot be done now. */
    off?: string | null;
    run: () => void;
  }
  const items = $derived.by((): Item[] => {
    const lite = viewer.solidOnly ? t(lang, viewer.compare ? "notInCompare" : "notOnLite") : null;
    const cell = named?.cell;
    const about: Item[] =
      cell === undefined
        ? [
            { label: "wholeFigureView", icon: ScanSearch, hint: "F", run: () => viewer.comeTo([]) },
            { label: "resetView", icon: House, hint: "0", run: () => viewer.resetView() },
          ]
        : [
            {
              label: viewer.highlight.has(cell) ? "unhighlightIt" : "highlightIt",
              icon: Highlighter,
              hint: t(lang, "aClick"),
              run: () => viewer.toggleHighlight([cell]),
            },
            { label: "comeToIt", icon: ScanSearch, hint: t(lang, "twoClicks"), run: () => viewer.comeTo([cell]) },
            { label: "hideIt", icon: EyeOff, off: lite, run: () => viewer.hide([cell]) },
            {
              label: "isolateIt",
              icon: Focus,
              off: lite,
              run: () => {
                viewer.setHighlight([cell]);
                viewer.setMode("isolate");
              },
            },
          ];
    const all: Item = { label: "showAll", icon: Eye, hint: mac ? "⇧H" : "Shift H", run: () => viewer.showAgain() };
    return viewer.hidden.size && !lite ? [...about, all] : about;
  });

  const close = () => {
    viewer.asked = null;
    viewer.canvas.focus({ preventScroll: true });
  };
  function choose(item: Item) {
    if (item.off) return;
    close();
    item.run();
  }

  // at the pointer, inside the stage; the first item has focus
  const menu: Action<HTMLElement, { x: number; y: number }> = (node, at) => {
    const buttons = () => [...node.querySelectorAll<HTMLElement>('[role="menuitem"]')];
    const place = ({ x, y }: { x: number; y: number }) => {
      const stage = viewer.canvas.getBoundingClientRect();
      const within = (v: number, size: number, most: number) => Math.max(8, Math.min(v, most - size - 8));
      node.style.left = `${within(x - stage.left + 2, node.offsetWidth, stage.width)}px`;
      node.style.top = `${within(y - stage.top + 2, node.offsetHeight, stage.height)}px`;
      buttons()[0]?.focus({ preventScroll: true });
    };
    const key = (e: KeyboardEvent) => {
      const list = buttons();
      const i = list.indexOf(document.activeElement as HTMLElement);
      const to: Record<string, number> = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: list.length - 1 };
      if (e.key in to) list[(to[e.key] + list.length) % list.length].focus();
      else if (e.key === "Escape" || e.key === "Tab") close();
      else return;
      e.preventDefault();
      e.stopPropagation();
    };
    const outside = (e: Event) => {
      if (node.contains(e.target as Node)) return;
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
    place(at);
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
  {@const title = named ? structureName(named, lang) : t(lang, "viewMenu")}
  <div
    class="stage-menu float"
    role="menu"
    tabindex="-1"
    aria-label={title}
    oncontextmenu={(e) => e.preventDefault()}
    use:menu={asked}
  >
    <p class="menu-title" aria-hidden="true">
      {title}
      {#if named?.names.la && !title.toLowerCase().startsWith(named.names.la.toLowerCase())}
        <small lang="la">{named.names.la}</small>
      {/if}
    </p>
    {#each items as item (item.label)}
      <button role="menuitem" tabindex="-1" aria-disabled={!!item.off || undefined} onclick={() => choose(item)}>
        <item.icon size={15} strokeWidth={1.75} />
        <span>
          {t(lang, item.label)}{#if item.off}<small>{item.off}</small>{/if}
        </span>
        {#if item.hint && !phone.on}<kbd aria-hidden="true">{item.hint}</kbd>{/if}
      </button>
    {/each}
  </div>
{/if}
