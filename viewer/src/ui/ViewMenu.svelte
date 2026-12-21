<script lang="ts">
  import ArrowDown from "@lucide/svelte/icons/arrow-down";
  import ArrowLeft from "@lucide/svelte/icons/arrow-left";
  import ArrowRight from "@lucide/svelte/icons/arrow-right";
  import ArrowUp from "@lucide/svelte/icons/arrow-up";
  import Minus from "@lucide/svelte/icons/minus";
  import Plus from "@lucide/svelte/icons/plus";
  import Rotate3d from "@lucide/svelte/icons/rotate-3d";
  import { untrack } from "svelte";
  import type { Action } from "svelte/action";
  import { Hold } from "../engine/hold";
  import {
    CAMERA_KEYS,
    type CameraAction,
    type CameraKey,
    type ScrollUse,
    ariaKeys,
    keyText,
  } from "../engine/navigate";
  import { type Key, clipName, poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import RailMenu from "./RailMenu.svelte";
  import { tip } from "./tip";

  // The camera without dragging or gestures: orbit, pan and zoom by steps (held, they move on), the six views, fit and
  // reset, each naming its key on the stage, and what a two-finger scroll does. An item of the rail like Layers and
  // Scene, a disclosure, not a menu: it holds a setting too. It also keeps the stage's name, its help and its live
  // region current (index.html, by the canvas).
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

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

  // A button of orbit, pan or zoom: a click or a press of Enter or Space steps once, held it moves on (engine/hold.ts)
  // until let go, the pointer leaves, focus leaves or the window loses it. The click that ends a press steps no more;
  // a click alone (assistive technology) steps once.
  const hold = new Hold((action) => viewer.navigate(action));
  const holdable: Action<HTMLButtonElement, CameraAction> = (node, initial) => {
    let action = initial;
    let pressed = false;
    const press = () => ((pressed = true), hold.press(action));
    const letGo = () => {
      hold.release();
      setTimeout(() => (pressed = false)); // after the click that ends the press
    };
    const down = (e: PointerEvent) => e.button === 0 && press();
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      if (!e.repeat) press();
    };
    const keyUp = (e: KeyboardEvent) => (e.key === "Enter" || e.key === " ") && letGo();
    const click = () => (pressed ? undefined : viewer.navigate(action));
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

  // the stage's name says what it shows
  const shown = $derived(
    viewer.figure.clip
      ? clipName(lang, viewer.figure.clip)
      : viewer.figure.pose
        ? poseName(lang, viewer.figure.pose)
        : viewer.figure.own.angles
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
  // before the rail was shown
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

<RailMenu id="view-menu" kind="view-menu" name={t(lang, "viewMenu")} note={t(lang, "viewMenuNote")}>
  {#snippet icon()}
    <Rotate3d size={16} strokeWidth={1.75} />
  {/snippet}
  <div class="view-grid">
    {#each STEPS as step (step.id)}
      <span class="name" id="view-{step.id}">{t(lang, step.label)}</span>
      <div class="seg" role="group" aria-labelledby="view-{step.id}">
        {#each ARROWS as arrow (arrow.dir)}
          {@const k = row(`${step.id}-${arrow.dir}`)}
          <button
            aria-label={t(lang, k.label)}
            aria-keyshortcuts={ariaKeys(k.keys)}
            use:holdable={k.action}
            use:tip={`${t(lang, k.label)} (${keysOf(k)})`}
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
          aria-keyshortcuts={ariaKeys(k.keys)}
          use:holdable={k.action}
          use:tip={`${t(lang, k.label)} (${keysOf(k)})`}
        >
          <zoom.icon size={14} strokeWidth={2} />
        </button>
      {/each}
    </div>
    <kbd>{keysOf(row("zoom-out"))} {keyText("+", mac)}</kbd>
    <div class="seg views">
      {#each VIEWS as id (id)}
        {@const k = row(id)}
        <!-- named by its word; the key hidden from assistive technology, which hears aria-keyshortcuts; Fit says what
             it fits -->
        <button
          aria-keyshortcuts={ariaKeys(k.keys)}
          onclick={() => viewer.navigate(k.action)}
          use:tip={id === "frame" ? { note: t(lang, k.label) } : null}
        >
          <span>{t(lang, id === "frame" ? "fit" : id === "reset" ? "resetShort" : k.label)}</span>
          <kbd aria-hidden="true">{keysOf(k)}</kbd>
        </button>
      {/each}
    </div>
    <div class="rule"></div>
    <div class="scroll-use">
      <span class="name" id="view-scroll">{t(lang, "scrollUse")}</span>
      <div class="seg" role="group" aria-labelledby="view-scroll">
        {#each SCROLL as s (s.use)}
          <button
            aria-pressed={viewer.scrollUse === s.use}
            onclick={() => viewer.setScrollUse(s.use)}
            use:tip={{ note: t(lang, "scrollNote") }}
          >
            {t(lang, s.label)}
          </button>
        {/each}
      </div>
    </div>
  </div>
</RailMenu>

<style>
  /* name, buttons and key per line; the views two by two across, closed off by a hairline from the setting */
  .view-grid {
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
    font-size: var(--text-2);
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
