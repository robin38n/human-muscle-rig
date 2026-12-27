<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import Pause from "@lucide/svelte/icons/pause";
  import Play from "@lucide/svelte/icons/play";
  import Repeat from "@lucide/svelte/icons/repeat";
  import X from "@lucide/svelte/icons/x";
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";
  import Range from "./Range.svelte";
  import Seg from "./Seg.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const SPEEDS = [0.25, 0.5, 1];
  const lang = $derived(viewer.lang);
  const duration = $derived(viewer.figure.clips[viewer.figure.clip ?? ""]?.duration ?? 1);
  const playLabel = $derived(t(lang, viewer.playing ? "pause" : "play"));
  const seconds = $derived(t(lang, "seconds"));
</script>

<div class="transport float">
  <button
    class="play"
    aria-label={playLabel}
    aria-keyshortcuts="Space"
    onclick={() => viewer.togglePlay()}
    {@attach fromAction(tip, () => t(lang, "withKey", { label: playLabel, key: t(lang, "spaceKey") }))}
  >
    {#if viewer.playing}
      <Pause size={15} fill="currentColor" strokeWidth={0} />
    {:else}
      <Play size={15} fill="currentColor" strokeWidth={0} />
    {/if}
  </button>
  <span class="clip-name">{clipName(lang, viewer.figure.clip ?? "")}</span>
  <Range
    min={0}
    max={duration}
    step={0.01}
    value={viewer.figure.time}
    label={t(lang, "time")}
    valuetext="{viewer.figure.time.toFixed(2)} / {duration.toFixed(2)} {seconds}"
    oninput={(v) => viewer.scrub(v)}
  />
  <span class="time num">{viewer.figure.time.toFixed(2)} / {duration.toFixed(2)} {t(lang, "seconds")}</span>
  {#if phone.on}
    <button
      class="btn num"
      aria-label="{t(lang, 'speed')}: {viewer.speed}×"
      onclick={() => (viewer.speed = SPEEDS[(SPEEDS.indexOf(viewer.speed) + 1) % SPEEDS.length])}
    >
      {viewer.speed}×
    </button>
  {:else}
    <Seg
      label={t(lang, "speed")}
      options={SPEEDS.map((s) => ({ id: s, text: `${s}×` }))}
      value={viewer.speed}
      onchoose={(s) => (viewer.speed = s)}
    />
  {/if}
  <button
    class="icon-btn"
    aria-pressed={viewer.loop}
    aria-label={t(lang, "loop")}
    onclick={() => (viewer.loop = !viewer.loop)}
    {@attach fromAction(tip, () => t(lang, "loop"))}
  >
    <Repeat size={16} strokeWidth={1.75} />
  </button>
  <button
    class="icon-btn"
    aria-label={t(lang, "close")}
    onclick={() => viewer.closeClip()}
    {@attach fromAction(tip, () => t(lang, "close"))}
  >
    <X size={16} strokeWidth={1.75} />
  </button>
</div>
