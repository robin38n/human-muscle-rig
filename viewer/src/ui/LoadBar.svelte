<script lang="ts">
  import X from "@lucide/svelte/icons/x";
  import { clipName, figureName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { RIB, RIB_SPEED, SHOW_AFTER, SHOW_AT_LEAST, ribRate, shownShare } from "./progress";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // what is waited for, by name: the body chosen, else a clip whose frames are placed
  const clip = $derived(viewer.figure.loading);
  const loading = $derived(viewer.coming ? figureName(lang, viewer.coming) : clip ? clipName(lang, clip.clip) : null);
  const done = $derived(viewer.coming ? viewer.arrived : (clip?.done ?? 1));
  let shown = $state<string | null>(null); // what the bar names; null while it is hidden
  let since = 0;

  // a bar once a load has gone on for SHOW_AFTER, kept at least SHOW_AT_LEAST once shown (./progress)
  $effect(() => {
    if (loading !== null) {
      if (shown !== null) {
        shown = loading;
        return;
      }
      const show = setTimeout(() => ([shown, since] = [loading, performance.now()]), SHOW_AFTER);
      return () => clearTimeout(show);
    }
    if (shown === null) return;
    const hide = setTimeout(() => (shown = null), Math.max(0, SHOW_AT_LEAST - (performance.now() - since)));
    return () => clearTimeout(hide);
  });

  // ribs that run back against the fill, slower as it fills (./progress); still where motion is to be reduced
  function ribs(node: HTMLElement, share: number) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const run = node.animate([{ transform: "translateX(0)" }, { transform: `translateX(-${RIB}px)` }], {
      duration: (RIB / RIB_SPEED) * 1000,
      iterations: Infinity,
    });
    run.playbackRate = ribRate(share);
    return {
      update: (next: number) => run.updatePlaybackRate(ribRate(next)),
      destroy: () => run.cancel(),
    };
  }
</script>

{#if shown !== null}
  {@const label = t(lang, "loading", { name: shown })}
  <div class="loadbar float">
    <span class="load-name">{label}</span>
    <div
      class="load-track"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(done * 100)}
    >
      <div class="load-fill" style="width: {shownShare(done) * 100}%">
        <div class="load-ribs" style="right: -{RIB}px; background-size: {RIB}px {RIB}px" use:ribs={done}></div>
      </div>
    </div>
    <button
      class="icon-btn"
      aria-label={t(lang, "cancelLoad")}
      onclick={() => viewer.cancelLoad()}
      use:tip={t(lang, "cancelLoad")}
    >
      <X size={16} strokeWidth={1.75} />
    </button>
  </div>
{/if}
