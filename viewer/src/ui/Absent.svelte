<script lang="ts">
  import { laterName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import type { Later } from "../state/figure.svelte";

  // Under the choice of a part of the figure: why it cannot be loaded. Chosen again, it is tried again.
  let { viewer, part }: { viewer: Viewer; part: Later } = $props();
  const reason = $derived(viewer.figure.missing[part]?.problem);
</script>

{#if reason}
  <p class="reason hint">{t(viewer.lang, "cannotPlace", { name: laterName(viewer.lang, part), reason })}</p>
{/if}
