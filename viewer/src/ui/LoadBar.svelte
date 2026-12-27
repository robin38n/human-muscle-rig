<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import X from "@lucide/svelte/icons/x";
  import { clipName, figureName, laterName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import type { Later } from "../state/figure.svelte";
  import { phone } from "./phone.svelte";
  import { SHOW_AFTER, SHOW_AT_LEAST, fill } from "./progress";
  import { library as shelf } from "./shared.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // what is waited for, by name: the body chosen, else a part of the figure that something chosen takes, a clip whose
  // frames are placed, or the library while a list that shows it is open
  const wait = $derived.by((): { name: string; done: number; stop: () => void } | null => {
    const { coming, figure, tab } = viewer;
    const { library } = figure.missing;
    const stop = () => viewer.cancelLoad();
    if (coming) return { name: figureName(lang, coming), done: viewer.arrived, stop };
    const [part] = Object.keys(viewer.wanted) as Later[];
    if (part) return { name: laterName(lang, part), done: figure.missing[part]?.share ?? 1, stop };
    if (figure.loading) return { name: clipName(lang, figure.loading.clip), done: figure.loading.done, stop };
    if (!library || library.problem || shelf.left) return null;
    if ((tab !== "poses" && tab !== "moves") || (phone.on && !phone.open)) return null;
    return { name: laterName(lang, "library"), done: library.share, stop: () => (shelf.left = true) };
  });
  const loading = $derived(wait?.name ?? null);
  const done = $derived(wait?.done ?? 1);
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
</script>

{#if shown !== null}
  {const label = $derived(t(lang, "loading", { name: shown }))}
  <div class="loadbar float">
    <span class="load-name">{label}</span>
    <div
      class="load-track"
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      {@attach (track) => fill(track as HTMLElement, done)}
    >
      <div class="load-fill"><div class="load-ribs"></div></div>
    </div>
    <button
      class="icon-btn"
      aria-label={t(lang, "cancelLoad")}
      onclick={() => wait?.stop()}
      {@attach fromAction(tip, () => t(lang, "cancelLoad"))}
    >
      <X size={16} strokeWidth={1.75} />
    </button>
  </div>
{/if}
