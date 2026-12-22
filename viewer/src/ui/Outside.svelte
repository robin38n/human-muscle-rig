<script lang="ts">
  import { breachText, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  // What the own pose lies outside of, where a file or a clip brought it there: an edit leads back inside only.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const outside = $derived(viewer.figure.own.outside);
  const SHOWN = 3;
</script>

{#if outside.length}
  <div class="outside">
    <p>{t(lang, "outside")}</p>
    <ul>
      {#each outside.slice(0, SHOWN) as breach (breach.rule + breach.of)}
        <li>{breachText(lang, breach)}</li>
      {/each}
      {#if outside.length > SHOWN}
        <li>{t(lang, "outsideMore", { n: outside.length - SHOWN })}</li>
      {/if}
    </ul>
  </div>
{/if}
