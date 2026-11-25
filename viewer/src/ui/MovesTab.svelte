<script lang="ts">
  import Pause from "@lucide/svelte/icons/pause";
  import Play from "@lucide/svelte/icons/play";
  import type { Clip } from "../engine/meta";
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the opened file's clips first, then the examples it leaves as they are
  const mine = $derived(viewer.opened?.clips ?? []);
  const clips = $derived(viewer.meta.clips.filter((c) => !mine.some((m) => m.name === c.name)));
</script>

{#snippet choice(clip: Clip)}
  {@const on = viewer.clip === clip.name}
  <!-- the chosen move plays and pauses here as well as in the player -->
  <button class="choice" aria-pressed={on} onclick={() => (on ? viewer.togglePlay() : viewer.selectClip(clip.name))}>
    {#if on && viewer.playing}
      <Pause size={14} fill="currentColor" strokeWidth={0} />
    {:else}
      <Play size={14} fill="currentColor" strokeWidth={0} />
    {/if}
    {clipName(lang, clip.name)}
    <span class="meta num">{clip.duration.toFixed(1)} {t(lang, "seconds")}</span>
  </button>
{/snippet}

<div class="scroll">
  <div class="choices">
    {#if viewer.opened}
      <div class="list-head"><span class="file-name" title={viewer.opened.name}>{viewer.opened.name}</span></div>
      {#each mine as clip (clip.name)}
        {@render choice(clip)}
      {/each}
      <div class="list-head"><span>{t(lang, "examples")}</span></div>
    {/if}
    {#each clips as clip (clip.name)}
      {@render choice(clip)}
    {/each}
  </div>
  <p class="hint">{t(lang, "movesHint")}</p>
</div>
