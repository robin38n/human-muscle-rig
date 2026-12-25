<script lang="ts">
  import { CAMERA_KEYS, ariaKeys, keyText } from "../engine/navigate";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { onMac } from "./stagekeys";
  import { tip } from "./tip";

  // The six sides, fit, reset, the view before and all reset, two by two, each naming its key on the stage: in the View
  // menu, and near the head of a phone's View tab, as the model's axes go there while a sheet is open.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const mac = onMac();
  const VIEWS = ["front", "back", "left", "right", "top", "bottom", "frame", "reset", "previous"];
</script>

<div class="seg views">
  {#each VIEWS as id (id)}
    {@const k = CAMERA_KEYS.find((key) => key.id === id)!}
    {@const off = id === "previous" && !viewer.goesBack}
    <!-- named by its word; the key hidden from assistive technology, which hears aria-keyshortcuts; Fit says what
         it fits -->
    <button
      aria-keyshortcuts={ariaKeys(k.keys)}
      aria-disabled={off || undefined}
      onclick={() => !off && viewer.navigate(k.action)}
      use:tip={id === "frame" ? { note: t(lang, k.label) } : null}
    >
      <span>{t(lang, id === "frame" ? "fit" : k.label)}</span>
      <kbd aria-hidden="true">{k.keys.map((c) => keyText(c, mac)).join(" ")}</kbd>
    </button>
  {/each}
  <button aria-keyshortcuts="R" onclick={() => viewer.resetAll()} use:tip={{ note: t(lang, "resetAllNote") }}>
    <span>{t(lang, "resetAll")}</span>
    <kbd aria-hidden="true">R</kbd>
  </button>
</div>

<style>
  .views {
    grid-column: 1 / -1;
    justify-self: stretch;
    display: grid;
    grid-template-columns: repeat(2, minmax(max-content, 1fr));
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
