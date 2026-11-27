<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  // The first stop of Tab, shown only while it has focus: past the figure and the bar over it, to the panel's tabs.
  let { viewer }: { viewer: Viewer } = $props();

  function skip(e: MouseEvent) {
    e.preventDefault();
    document.getElementById(`tab-${viewer.tab}`)?.focus();
  }
</script>

{#if viewer.uiVisible}
  <a class="skip-link" href="#panel" onclick={skip}>{t(viewer.lang, "skipToPanel")}</a>
{/if}
