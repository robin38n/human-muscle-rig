<script lang="ts">
  import X from "@lucide/svelte/icons/x";
  import { t } from "../i18n";
  import { chipLabels, groupViews, newestFirst, shownOn } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { tip } from "./tip";

  // What is highlighted, as chips that each take theirs away: a tray under Anatomy's list, so that picking a row never
  // moves the list; with `line` (a phone) a line over the figure, the last picked first, as it names what was tapped.
  let { viewer, line = false }: { viewer: Viewer; line?: boolean } = $props();
  const lang = $derived(viewer.lang);
  const meta = $derived(viewer.figure.meta);
  const views = $derived(groupViews(meta, shownOn(meta, viewer.figure.shown, viewer.figure.head)));
  const selection = $derived(chipLabels(meta, views, viewer.highlight, lang));
</script>

{#snippet chips(list: typeof selection)}
  <div class="chips">
    {#each list as chip (chip.key)}
      <!-- the whole chip is the button that takes it away -->
      <button
        class="chip"
        aria-label="{t(lang, 'remove')}: {chip.name}"
        onclick={() => viewer.toggleHighlight(chip.cells)}
        use:tip={t(lang, "remove")}
      >
        <i class="lamp all"></i>{chip.name}<X size={12} />
      </button>
    {/each}
  </div>
{/snippet}
{#snippet clear()}
  <button class="link" onclick={() => viewer.setHighlight([])}>{t(lang, "clear")}</button>
{/snippet}

{#if !line}
  <div class="tray">
    {#if selection.length}
      <div class="tray-head">
        <span>{t(lang, "highlighted")}</span>
        {@render clear()}
      </div>
      {@render chips(selection)}
    {:else}
      <p class="hint">{t(lang, "pickHint")}</p>
    {/if}
  </div>
{:else if selection.length}
  <div class="picked">
    {@render chips(newestFirst(selection, viewer.highlight))}
    {#if selection.length > 1}{@render clear()}{/if}
  </div>
{/if}
