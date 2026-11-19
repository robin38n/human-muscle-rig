<script lang="ts">
  import Waypoints from "@lucide/svelte/icons/waypoints";
  import { poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const poses = $derived(Object.keys(viewer.meta.poses));
</script>

<div class="scroll">
  <div class="choices">
    {#if viewer.angles}
      <button class="choice" aria-pressed="true" onclick={() => viewer.setTab("joints")}>
        {t(lang, "custom")}
        <span class="meta">{t(lang, "editInJoints")}</span>
      </button>
    {/if}
    {#each poses as name (name)}
      <button
        class="choice"
        aria-pressed={viewer.pose === name && !viewer.clip}
        onclick={() => viewer.selectPose(name)}
      >
        {poseName(lang, name)}
      </button>
    {/each}
  </div>
</div>
<div class="tab-foot">
  <button class="btn" onclick={() => viewer.setTab("joints")}>
    <Waypoints size={15} strokeWidth={1.75} />{t(lang, "toJoints")}
  </button>
</div>
