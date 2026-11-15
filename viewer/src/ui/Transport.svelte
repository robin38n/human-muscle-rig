<script lang="ts">
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const SPEEDS = [0.25, 0.5, 1];
  const lang = $derived(viewer.lang);
  const duration = $derived(viewer.meta.clips.find((c) => c.name === viewer.clip)?.duration ?? 1);
</script>

<div class="transport">
  <button
    class="play"
    aria-label={viewer.playing ? t(lang, "pause") : t(lang, "play")}
    title={viewer.playing ? t(lang, "pause") : t(lang, "play")}
    onclick={() => viewer.togglePlay()}>{viewer.playing ? "❚❚" : "▶"}</button
  >
  <span class="clip-name">{clipName(lang, viewer.clip ?? "")}</span>
  <input
    class="scrub"
    type="range"
    min="0"
    max={duration}
    step="0.01"
    value={viewer.time}
    aria-label="Time"
    oninput={(e) => viewer.scrub(Number(e.currentTarget.value))}
  />
  <span class="time">{viewer.time.toFixed(2)} / {duration.toFixed(1)} {t(lang, "seconds")}</span>
  <div class="segmented" role="group" aria-label={t(lang, "speed")}>
    {#each SPEEDS as s (s)}
      <button class:on={viewer.speed === s} aria-pressed={viewer.speed === s} onclick={() => (viewer.speed = s)}
        >{s}×</button
      >
    {/each}
  </div>
  <label class="inline"><input type="checkbox" bind:checked={viewer.loop} />{t(lang, "loop")}</label>
  <button class="icon" aria-label={t(lang, "close")} title={t(lang, "close")} onclick={() => viewer.closeClip()}
    >✕</button
  >
</div>
