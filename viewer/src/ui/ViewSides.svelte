<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import { CAMERA_KEYS, ariaKeys, keyText } from "../engine/navigate";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";
  import { say } from "./shared.svelte";
  import { onMac } from "./stagekeys";
  import { tip } from "./tip";

  // The six sides, fit, reset, the view before and all reset, two by two, each naming its key on the stage: in the View
  // menu, and near the head of a phone's View tab, as the model's axes go there while a sheet is open; there three by
  // three, with undo, which has no key, and without the two ways back that stand over the figure.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const mac = onMac();
  const VIEWS = ["front", "back", "left", "right", "top", "bottom", "frame"];
  const views = $derived(phone.on ? VIEWS : [...VIEWS, "reset", "previous"]);
</script>

<div class="seg views">
  {#each views as id (id)}
    {const k = $derived(CAMERA_KEYS.find((key) => key.id === id)!)}
    {const off = $derived(id === "previous" && !viewer.goesBack)}
    <!-- named by its word; the key hidden from assistive technology, which hears aria-keyshortcuts -->
    <button
      aria-keyshortcuts={ariaKeys(k.keys)}
      aria-disabled={off || undefined}
      onclick={() => !off && viewer.navigate(k.action)}
      {@attach fromAction(tip, () => (id === "frame" ? { note: t(lang, "fitNote") } : null))}
    >
      <span>{t(lang, k.label)}</span>
      <kbd aria-hidden="true">{k.keys.map((c) => keyText(c, mac)).join(" ")}</kbd>
    </button>
  {/each}
  {#if phone.on}
    <button onclick={() => !viewer.undo() && say(t(lang, "sayNoUndo"))}>{t(lang, "undo")}</button>
  {/if}
  <button
    aria-keyshortcuts="R"
    onclick={() => viewer.resetAll()}
    {@attach fromAction(tip, () => ({ note: t(lang, "resetAllNote") }))}
  >
    <span>{t(lang, "resetAll")}</span>
    <kbd aria-hidden="true">R</kbd>
  </button>
</div>

<style>
  .views {
    grid-column: 1 / -1;
    justify-self: stretch;
    display: grid;
    grid-template-columns: auto auto;
    margin-top: 4px;
  }
  button {
    display: inline-flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 0 10px;
  }
  kbd {
    font: inherit;
    font-size: var(--text-2);
    color: var(--ink-3);
    white-space: nowrap;
  }
</style>
