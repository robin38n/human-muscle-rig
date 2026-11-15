<script lang="ts">
  import { t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import JointBox from "./ui/JointBox.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import Panel from "./ui/Panel.svelte";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";

  let { viewer }: { viewer: Viewer } = $props();
</script>

{#if viewer.uiVisible}
  <Overlay {viewer} />
  <Toolbar {viewer} />
  {#if viewer.editing && viewer.handle}
    <JointBox {viewer} />
  {/if}
  <div class="stage-foot">
    {#if viewer.clip}
      <Transport {viewer} />
    {/if}
    <button class="quiet" onclick={() => viewer.resetView()}>{t(viewer.lang, "resetView")}</button>
  </div>
  <Panel {viewer} />
{/if}
