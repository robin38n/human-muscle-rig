<script lang="ts">
  import ArrowDown from "@lucide/svelte/icons/arrow-down";
  import ArrowLeft from "@lucide/svelte/icons/arrow-left";
  import ArrowRight from "@lucide/svelte/icons/arrow-right";
  import ArrowUp from "@lucide/svelte/icons/arrow-up";
  import Minus from "@lucide/svelte/icons/minus";
  import Plus from "@lucide/svelte/icons/plus";
  import { CAMERA_KEYS, type CameraKey, type ScrollUse, ariaKeys, keyText } from "../engine/navigate";
  import { type Key, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { holdable } from "./holdable";
  import Seg from "./Seg.svelte";
  import { onMac } from "./stagekeys";
  import { tip } from "./tip";

  // The camera without dragging or gestures: orbit, pan and zoom by steps (held, they move on), the six views, fit and
  // reset, each naming its key on the stage; then with perspective or without, and what a two-finger scroll does. A phone
  // has neither keys nor a scroll.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const mac = onMac();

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

  const held = holdable((action, step) => viewer.navigate(action, true, step));
</script>

<div class="view-grid">
  {#each STEPS as step (step.id)}
    <span class="name" id="view-{step.id}">{t(lang, step.label)}</span>
    <div class="seg" role="group" aria-labelledby="view-{step.id}">
      {#each ARROWS as arrow (arrow.dir)}
        {@const k = row(`${step.id}-${arrow.dir}`)}
        <button
          aria-label={t(lang, k.label)}
          aria-keyshortcuts={ariaKeys(k.keys)}
          use:held={k.action}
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
        use:held={k.action}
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
  <div class="view-setting">
    <span class="name" id="view-projection">{t(lang, "projection")}</span>
    <Seg
      labelledby="view-projection"
      options={[
        { id: false, text: t(lang, "perspective"), note: t(lang, "perspectiveNote") },
        { id: true, text: t(lang, "parallel"), note: t(lang, "parallelNote") },
      ]}
      value={viewer.parallel}
      onchoose={(on) => viewer.setParallel(on)}
    />
  </div>
  <div class="view-setting scroll-use">
    <span class="name" id="view-scroll">{t(lang, "scrollUse")}</span>
    <Seg
      labelledby="view-scroll"
      options={SCROLL.map((s) => ({ id: s.use, text: t(lang, s.label), note: t(lang, "scrollNote") }))}
      value={viewer.scrollUse}
      onchoose={(use) => viewer.setScrollUse(use)}
    />
  </div>
</div>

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
  .seg button,
  .view-setting :global(button) {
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
  .view-setting {
    grid-column: 1 / -1;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    white-space: nowrap;
  }
</style>
