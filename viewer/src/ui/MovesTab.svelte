<script lang="ts">
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
</script>

<div class="cards">
  {#each viewer.meta.clips as clip (clip.name)}
    {@const on = viewer.clip === clip.name}
    <button class="card" class:on aria-pressed={on} onclick={() => viewer.selectClip(clip.name)}>
      {clipName(lang, clip.name)} <span class="count">{clip.duration.toFixed(1)} {t(lang, "seconds")}</span>
    </button>
  {/each}
</div>
