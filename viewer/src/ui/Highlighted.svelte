<script lang="ts">
  import Eye from "@lucide/svelte/icons/eye";
  import X from "@lucide/svelte/icons/x";
  import { t } from "../i18n";
  import { chipLabels, groupViews, newestFirst, shownOn } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { tip } from "./tip";

  // What is highlighted, as chips that each take theirs away, with what can be done with all of it, and under it what was
  // taken away from the figure: a tray under Anatomy's list, so that picking a row never moves the list; with `line` (a
  // phone) a line over the figure of what is highlighted, the last picked first, as it names what was tapped.
  let { viewer, line = false }: { viewer: Viewer; line?: boolean } = $props();
  const lang = $derived(viewer.lang);
  const meta = $derived(viewer.figure.meta);
  const views = $derived(groupViews(meta, shownOn(meta, viewer.figure.shown, viewer.figure.head)));
  const selection = $derived(chipLabels(meta, views, viewer.highlight, lang));
  const away = $derived(viewer.solidOnly ? [] : chipLabels(meta, views, viewer.hidden, lang)); // the full model's alone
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
        <button class="link" onclick={() => viewer.showAgain()}>{t(lang, "showAll")}</button>
      </div>
      <div class="chips">
        {#each away as chip (chip.key)}
          <button
            class="chip"
            aria-label="{t(lang, 'showIt')}: {chip.name}"
            onclick={() => viewer.showAgain(chip.cells)}
            use:tip={t(lang, "showIt")}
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
