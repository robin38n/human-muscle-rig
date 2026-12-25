<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";

  // What of the figure is out of sight, and the way back to all of it: at the stage's top, while Isolate is on or structures
  // are hidden, which are not counted where Anatomy's tray lists them (`listed`).
  let { viewer, listed }: { viewer: Viewer; listed: boolean } = $props();
  const lang = $derived(viewer.lang);
  const text = $derived.by(() => {
    const isolated = viewer.mode === "isolate";
    if (isolated && !viewer.highlight.size) return t(lang, "isolateEmpty");
    const hidden = listed || viewer.solidOnly ? 0 : viewer.hidden.size;
    const parts = [isolated && t(lang, "isolated"), hidden && t(lang, "sayHidden", { n: hidden })];
    return parts.filter(Boolean).join(", ");
  });

  function showAll() {
    viewer.showAll();
    if (!phone.on) viewer.canvas.focus({ preventScroll: true }); // the button goes
  }
</script>

{#if text}
  <div class="stage-note">
    <p class="float">
      <span>{text}</span>
      <button class="link" onclick={showAll}>{t(lang, "showAll")}</button>
    </p>
  </div>
{/if}
