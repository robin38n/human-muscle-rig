<script lang="ts">
  import { t } from "../i18n";
  import type { Tab, Viewer } from "../state.svelte";
  import DebugTab from "./DebugTab.svelte";
  import MovesTab from "./MovesTab.svelte";
  import MusclesTab from "./MusclesTab.svelte";
  import PosesTab from "./PosesTab.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const TABS: Tab[] = ["muscles", "poses", "moves", "debug"];
</script>

<aside id="panel">
  <div class="tabs" role="tablist">
    {#each TABS as tab (tab)}
      <button
        role="tab"
        class:on={viewer.tab === tab}
        aria-selected={viewer.tab === tab}
        onclick={() => (viewer.tab = tab)}
      >
        {t(viewer.lang, tab)}
      </button>
    {/each}
  </div>
  <div class="tab-body">
    {#if viewer.tab === "muscles"}
      <MusclesTab {viewer} />
    {:else if viewer.tab === "poses"}
      <PosesTab {viewer} />
    {:else if viewer.tab === "moves"}
      <MovesTab {viewer} />
    {:else}
      <DebugTab {viewer} />
    {/if}
  </div>
  <footer>{viewer.meta.attribution}</footer>
</aside>
