<script lang="ts">
  import ArrowDown from "@lucide/svelte/icons/arrow-down";
  import ArrowLeft from "@lucide/svelte/icons/arrow-left";
  import ArrowRight from "@lucide/svelte/icons/arrow-right";
  import ArrowUp from "@lucide/svelte/icons/arrow-up";
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import Minus from "@lucide/svelte/icons/minus";
  import Plus from "@lucide/svelte/icons/plus";
  import Rotate3d from "@lucide/svelte/icons/rotate-3d";
  import { untrack } from "svelte";
  import { CAMERA_KEYS, type CameraKey, type ScrollUse, ariaKeys, keyText } from "../engine/navigate";
  import { type Key, clipName, poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { inside } from "./inside";

  // The camera without dragging or gestures: orbit, pan and zoom by steps, the six views, fit and reset, each naming
  // its key on the stage, and what a two-finger scroll does. A disclosure like Layers and Scene, not a menu: it holds
  // a setting too. It also keeps the stage's name, its help and its live region current (index.html, by the canvas).
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  let open = $state(false);
  let menu: HTMLElement | undefined = $state();
  let button: HTMLButtonElement | undefined = $state();

  const row = (id: string) => CAMERA_KEYS.find((k) => k.id === id)!;
  const keysOf = (k: CameraKey) => k.keys.map((c) => keyText(c, mac)).join(" ");
  const STEPS = [
    { id: "orbit", label: "viewOrbit", modifier: "Shift" },
    { id: "pan", label: "viewPan", modifier: "Alt" },
  ] as const;
  const ARROWS = [
    { dir: "left", icon: ArrowLeft },
    { dir: "right", icon: ArrowRight },
    { dir: "up", icon: ArrowUp },
    { dir: "down", icon: ArrowDown },
  ];
  const ZOOMS = [
    { id: "zoom-out", icon: Minus },
    { id: "zoom-in", icon: Plus },
  ];
  const VIEWS = ["front", "back", "left", "right", "top", "bottom", "frame", "reset"];
  const SCROLL: { use: ScrollUse; label: Key }[] = [
    { use: "turn", label: "scrollTurn" },
    { use: "zoom", label: "scrollZoom" },
  ];

  function outside(e: PointerEvent) {
    if (open && !menu?.contains(e.target as Node)) open = false;
  }
  // Escape closes it, and focus that was in it goes back to its button
  function key(e: KeyboardEvent) {
    if (e.key !== "Escape" || !open) return;
    open = false;
    if (menu?.contains(document.activeElement)) button?.focus();
  }

  // the stage's name says what it shows
  const shown = $derived(
    viewer.clip
      ? clipName(lang, viewer.clip)
      : viewer.pose
        ? poseName(lang, viewer.pose)
        : viewer.angles
          ? t(lang, "custom")
          : poseName(lang, "rest"),
  );
  $effect(() => {
    viewer.canvas.setAttribute("aria-label", t(lang, "stageLabel", { name: shown }));
    viewer.canvas.setAttribute("aria-roledescription", t(lang, "stageRole"));
    const help = document.getElementById("stage-help");
    if (help) help.textContent = t(lang, "stageHelp");
  });
  // a change of view by key or here is read once, the last of quick presses, about 400 ms after it; not one made
  // before the bar was shown
  const before = untrack(() => viewer.viewNote?.n);
  $effect(() => {
    const note = viewer.viewNote;
    const status = document.getElementById("stage-status");
    if (!note || note.n === before || !status) return;
    const text = untrack(() => {
      const word = (k?: Key) => (k ? t(viewer.lang, k) : "");
      return t(viewer.lang, note.text, { side: word(note.side), height: word(note.height) });
    });
    status.textContent = "";
    const timer = setTimeout(() => (status.textContent = text), 400);
    return () => clearTimeout(timer);
  });
</script>

<svelte:window onpointerdown={outside} onkeydown={key} />

<div class="menu view-menu" bind:this={menu}>
  <button
    bind:this={button}
    class="bar-button float"
    title={t(lang, "viewMenuNote")}
    aria-label={t(lang, "viewMenu")}
    aria-expanded={open}
    aria-controls="view-menu"
    onclick={() => (open = !open)}
  >
    <Rotate3d size={16} strokeWidth={1.75} />
    <span class="label">{t(lang, "viewMenu")}</span>
    <ChevronDown size={14} />
  </button>
  {#if open}
    <div id="view-menu" class="popover float" role="group" aria-label={t(lang, "viewMenu")} use:inside>
      {#each STEPS as step (step.id)}
        <span class="name" id="view-{step.id}">{t(lang, step.label)}</span>
        <div class="seg" role="group" aria-labelledby="view-{step.id}">
          {#each ARROWS as arrow (arrow.dir)}
            {@const k = row(`${step.id}-${arrow.dir}`)}
            <button
              aria-label={t(lang, k.label)}
              title="{t(lang, k.label)} ({keysOf(k)})"
              aria-keyshortcuts={ariaKeys(k.keys)}
              onclick={() => viewer.navigate(k.action)}
            >
              <arrow.icon size={14} strokeWidth={2} />
            </button>
          {/each}
        </div>
        <kbd>{t(lang, "withArrows", { key: keyText(step.modifier, mac) })}</kbd>
      {/each}
      <span class="name" id="view-zoom">{t(lang, "viewZoom")}</span>
      <div class="seg" role="group" aria-labelledby="view-zoom">
        {#each ZOOMS as zoom (zoom.id)}
          {@const k = row(zoom.id)}
          <button
            aria-label={t(lang, k.label)}
            title="{t(lang, k.label)} ({keysOf(k)})"
            aria-keyshortcuts={ariaKeys(k.keys)}
            onclick={() => viewer.navigate(k.action)}
          >
            <zoom.icon size={14} strokeWidth={2} />
          </button>
        {/each}
      </div>
      <kbd>{keysOf(row("zoom-out"))} {keyText("+", mac)}</kbd>
      <div class="seg views">
        {#each VIEWS as id (id)}
          {@const k = row(id)}
          <button
            aria-label={t(lang, k.label)}
            title={id === "frame" || id === "reset" ? t(lang, k.label) : undefined}
            aria-keyshortcuts={ariaKeys(k.keys)}
            onclick={() => viewer.navigate(k.action)}
          >
            <span>{t(lang, id === "frame" ? "fit" : id === "reset" ? "resetShort" : k.label)}</span>
            <kbd aria-hidden="true">{keysOf(k)}</kbd>
          </button>
        {/each}
      </div>
      <div class="rule"></div>
      <div class="scroll-use">
        <span class="name" id="view-scroll" title={t(lang, "scrollNote")}>{t(lang, "scrollUse")}</span>
        <div class="seg" role="group" aria-labelledby="view-scroll">
          {#each SCROLL as s (s.use)}
            <button
              aria-pressed={viewer.scrollUse === s.use}
              title={t(lang, "scrollNote")}
              onclick={() => viewer.setScrollUse(s.use)}
            >
              {t(lang, s.label)}
            </button>
          {/each}
        </div>
      </div>
    </div>
  {/if}
</div>

<style>
  /* name, buttons and key per line; the views two by two across, closed off by a hairline from the setting */
  .popover {
    display: grid;
    grid-template-columns: auto auto auto;
    align-items: center;
    gap: 6px 12px;
    padding: 10px 10px 8px 12px;
  }
  .name {
    color: var(--ink-2);
  }
  .seg {
    justify-self: start;
  }
  .seg button {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 28px;
    padding: 0 7px;
  }
  kbd {
    justify-self: end;
    font: inherit;
    font-size: 12px;
    color: var(--ink-3);
    white-space: nowrap;
  }
  .views {
    grid-column: 1 / -1;
    justify-self: stretch;
    display: grid;
    grid-template-columns: repeat(2, minmax(max-content, 1fr));
    margin-top: 4px;
  }
  .views button {
    justify-content: space-between;
    gap: 12px;
    padding: 0 10px;
  }
  /* the first label the bar gives up (app.css, "Where the bar is tight"); its chevron goes with the menus' */
  @container (max-width: 1250px) {
    .label {
      display: none;
    }
  }
  .rule {
    grid-column: 1 / -1;
    height: 1px;
    margin-top: 2px;
    background: var(--line);
  }
  .scroll-use {
    grid-column: 1 / -1;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    white-space: nowrap;
  }
</style>
