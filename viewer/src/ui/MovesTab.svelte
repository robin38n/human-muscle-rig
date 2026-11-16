<script lang="ts">
  import Pause from "@lucide/svelte/icons/pause";
  import Play from "@lucide/svelte/icons/play";
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
</script>

<div class="scroll">
  <div class="choices">
    {#each viewer.meta.clips as clip (clip.name)}
      {@const on = viewer.clip === clip.name}
      <!-- the chosen move plays and pauses here as well as in the player -->
      <button
        class="choice"
        aria-pressed={on}
        onclick={() => (on ? viewer.togglePlay() : viewer.selectClip(clip.name))}
      >
        {#if on && viewer.playing}
          <Pause size={14} fill="currentColor" strokeWidth={0} />
        {:else}
          <Play size={14} fill="currentColor" strokeWidth={0} />
        {/if}
        {clipName(lang, clip.name)}
        <span class="meta num">{clip.duration.toFixed(1)} {t(lang, "seconds")}</span>
      </button>
    {/each}
  </div>
  <p class="hint">{t(lang, "movesHint")}</p>
</div>
