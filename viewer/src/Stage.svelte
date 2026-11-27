<script lang="ts">
  import { t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import KeysHint from "./ui/KeysHint.svelte";
  import Legend from "./ui/Legend.svelte";
  import LoadBar from "./ui/LoadBar.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";

  // What is drawn over the figure, in the page's main landmark beside the canvas (index.html).
  let { viewer }: { viewer: Viewer } = $props();
  let bar = $state(0); // height of the toolbar
</script>

{#if viewer.uiVisible}
  <div class="stage">
    <h1 class="sr-only">{t(viewer.lang, "pageTitle", { name: viewer.meta.name })}</h1>
    <Overlay {viewer} below={bar + 12} />
    <Toolbar {viewer} bind:height={bar} />
    <div class="stage-foot">
      <KeysHint {viewer} />
      <Legend {viewer} />
      <LoadBar {viewer} />
      {#if viewer.clip}
        <Transport {viewer} />
      {/if}
      <p class="credit">{viewer.meta.attribution}</p>
    </div>
  </div>
{/if}
