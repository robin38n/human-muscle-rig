<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";

  // What of the figure is out of sight, and the way back to all of it: at the stage's top, while Isolate is on or structures
  // are hidden, which are not counted where Anatomy's tray lists them (`listed`). `height`: how high it is, which the names
  // of the figures in a comparison keep clear of.
  let { viewer, listed, height = $bindable(0) }: { viewer: Viewer; listed: boolean; height?: number } = $props();
  const lang = $derived(viewer.lang);
  const text = $derived.by(() => {
    const hidden = listed || viewer.solidOnly ? 0 : viewer.hidden.size;
    const isolated = viewer.mode === "isolate" && (viewer.highlight.size ? "isolated" : "sayHighlightNone");
    const parts = [isolated && t(lang, isolated), hidden && t(lang, "sayHidden", { n: hidden })];
    return parts.filter(Boolean).join(", ");
  });

  function showAll() {
    viewer.showAll();
    if (!phone.on) viewer.canvas.focus({ preventScroll: true }); // the button goes
  }
</script>

{#if text}
  <div class="stage-note" {@attach () => () => (height = 0)}>
    <p class="float" bind:offsetHeight={height}>
      <span>{text}</span>
      <button class="link" onclick={showAll}>{t(lang, "showAll")}</button>
    </p>
  </div>
{/if}
