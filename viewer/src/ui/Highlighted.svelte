<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import Eye from "@lucide/svelte/icons/eye";
  import X from "@lucide/svelte/icons/x";
  import { t } from "../i18n";
  import { type ChipLabel, chipLabels, groupViews, newestFirst, shownOn } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { tip } from "./tip";

  // What is highlighted, as chips whose name opens the menu of theirs and whose cross takes it away, with what can be done
  // with all of it, and under it what was taken away from the figure: a tray under Anatomy's list, so that picking a row
  // never moves the list; with `line` (a phone) a line over the figure of what is highlighted, the last picked first, as
  // it names what was tapped.
  let { viewer, line = false }: { viewer: Viewer; line?: boolean } = $props();
  const lang = $derived(viewer.lang);
  const meta = $derived(viewer.figure.meta);
  const views = $derived(groupViews(meta, shownOn(meta, viewer.figure.shown, viewer.figure.head)));
  const selection = $derived(chipLabels(meta, views, viewer.highlight, lang));
  const away = $derived(viewer.solidOnly ? [] : chipLabels(meta, views, viewer.hidden, lang)); // the full model's alone

  // the menu of a chip's structures (ui/StageMenu.svelte), or, open already, no longer
  function ask(from: HTMLElement, { cells, name }: ChipLabel) {
    const { left: x, bottom: y } = from.getBoundingClientRect();
    viewer.asked = viewer.asked ? null : { cells, name, from, x, y };
  }
</script>

{#snippet chips(list: ChipLabel[])}
  <div class="chips">
    {#each list as chip (chip.key)}
      <span class="chip">
        <button
          aria-haspopup="menu"
          aria-expanded={viewer.asked?.cells === chip.cells}
          onclick={(e) => ask(e.currentTarget, chip)}
        >
          <i class="lamp all"></i>{chip.name}
        </button>
        <button
          class="cross"
          aria-label="{t(lang, 'remove')}: {chip.name}"
          onclick={() => viewer.toggleHighlight(chip.cells)}
          {@attach fromAction(tip, () => t(lang, "remove"))}
        >
          <X size={12} />
        </button>
      </span>
    {/each}
  </div>
{/snippet}
{#snippet clear()}
  <button class="link" onclick={() => viewer.clearHighlight()}>{t(lang, "clear")}</button>
{/snippet}

{#if !line}
  <div class="tray">
    {#if selection.length}
      <div class="tray-head">
        <span>{t(lang, "highlighted")}</span>
        <button class="link" onclick={() => viewer.comeTo([...viewer.highlight], true)}>{t(lang, "comeToIt")}</button>
        {#if !viewer.solidOnly}
          <button class="link" onclick={() => viewer.hide([...viewer.highlight])}>{t(lang, "hideIt")}</button>
        {/if}
        {@render clear()}
      </div>
      {@render chips(selection)}
    {:else if !away.length}
      <p class="hint">{t(lang, "pickHint")}</p>
    {/if}
    {#if away.length}
      <div class="tray-head">
        <span>{t(lang, "takenAway")}</span>
        <button class="link" onclick={() => viewer.showAll()}>{t(lang, "showAll")}</button>
      </div>
      <div class="chips">
        {#each away as chip (chip.key)}
          <button
            class="chip"
            aria-label="{t(lang, 'showIt')}: {chip.name}"
            onclick={() => viewer.showAgain(chip.cells)}
            {@attach fromAction(tip, () => t(lang, "showIt"))}
          >
            {chip.name}<Eye size={12} />
          </button>
        {/each}
      </div>
    {/if}
  </div>
{:else if selection.length}
  <div class="picked">
    {@render chips(newestFirst(selection, viewer.highlight))}
    {#if selection.length > 1}{@render clear()}{/if}
  </div>
{/if}
