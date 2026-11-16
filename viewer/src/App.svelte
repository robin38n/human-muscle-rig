<script lang="ts">
  import type { Viewer } from "./state.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import Panel from "./ui/Panel.svelte";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";

  let { viewer }: { viewer: Viewer } = $props();
</script>

{#if viewer.uiVisible}
  <div class="stage">
    <Overlay {viewer} />
    <Toolbar {viewer} />
    <div class="stage-foot">
      {#if viewer.clip}
        <Transport {viewer} />
      {/if}
      <p class="credit">{viewer.meta.attribution}</p>
    </div>
  </div>
  <Panel {viewer} />
{/if}
