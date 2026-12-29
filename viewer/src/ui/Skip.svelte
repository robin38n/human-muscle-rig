<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();

  function skip(e: MouseEvent) {
    e.preventDefault();
    document.getElementById(`tab-${viewer.tab}`)?.focus();
  }
</script>

{#if viewer.uiVisible}
  <a class="skip-link" href="#panel" onclick={skip}>{t(viewer.lang, "skipToPanel")}</a>
{/if}
