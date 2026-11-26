<script lang="ts">
  import type { Viewer } from "./state.svelte";
  import Legend from "./ui/Legend.svelte";
  import LoadBar from "./ui/LoadBar.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import Panel from "./ui/Panel.svelte";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  let bar = $state(0); // height of the toolbar
</script>

{#if viewer.uiVisible}
  <div class="stage">
    <Overlay {viewer} below={bar + 12} />
    <Toolbar {viewer} bind:height={bar} />
    <div class="stage-foot">
      <Legend {viewer} />
      <LoadBar {viewer} />
      {#if viewer.clip}
        <Transport {viewer} />
      {/if}
      <p class="credit">{viewer.meta.attribution}</p>
    </div>
  </div>
  <Panel {viewer} />
{/if}
