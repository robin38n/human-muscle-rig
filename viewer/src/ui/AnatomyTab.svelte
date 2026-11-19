<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import Search from "@lucide/svelte/icons/search";
  import X from "@lucide/svelte/icons/x";
  import { layerName, regionName, t } from "../i18n";
  import { chipLabels, groupNames, groupViews, searchResults, sections, shownOn } from "../selection";
  import type { Viewer } from "../state.svelte";
  import GroupItem from "./GroupItem.svelte";
  import StructureRow from "./StructureRow.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  let query = $state("");
  const lang = $derived(viewer.lang);
  // what the model drawn shows: structures it lacks are not listed (one that is highlighted stays a chip)
  const shown = $derived(shownOn(viewer.meta, viewer.shown));
  const views = $derived(groupViews(viewer.meta, shown));
  const list = $derived(sections(viewer.meta, views));
  // a layer whose only group is the layer itself (tendons, head) is listed as that group
  const nested = $derived(list.filter((s) => s.kind === "region" || s.groups.length > 1));
  const single = $derived(list.filter((s) => s.kind === "layer" && s.groups.length === 1).map((s) => s.groups[0]));
  const found = $derived(searchResults(viewer.meta, views, query, shown));
  const owners = $derived(groupNames(views, lang));
  const selection = $derived(chipLabels(viewer.meta, views, viewer.highlight, lang));
  // body regions start open, the bones closed
  let closed: Record<string, boolean> = $state({ bones: true });
</script>

<div class="search">
  <Search size={15} strokeWidth={1.75} />
  <input type="search" placeholder={t(lang, "search")} aria-label={t(lang, "search")} bind:value={query} />
  {#if query}
    <button
      class="icon-btn"
      aria-label={t(lang, "clearSearch")}
      title={t(lang, "clearSearch")}
      onclick={() => (query = "")}
    >
      <X size={14} />
    </button>
  {/if}
</div>

<div class="scroll structure-list">
  {#if query.trim()}
    {#if found.groups.length}
      <section>
        <h3 class="found-head">
          {t(lang, "foundGroups")}
          <span class="count num">{found.groups.length}</span>
        </h3>
        {#each found.groups as view (view.group.id)}
          <GroupItem {viewer} {view} />
        {/each}
      </section>
    {/if}
    {#if found.rows.length}
      <section>
        <h3 class="found-head">
          {t(lang, "foundStructures")}
          <span class="count num">{found.rows.length}</span>
        </h3>
        {#each found.rows as row (row.key)}
          <StructureRow {viewer} {row} group={owners.get(row.first.id)} />
        {/each}
      </section>
    {/if}
    {#if !found.groups.length && !found.rows.length}
      <div class="empty">
        <p>{t(lang, "noMatches", { query: query.trim() })}</p>
        <button class="btn" onclick={() => (query = "")}>{t(lang, "clearSearch")}</button>
      </div>
    {/if}
  {:else}
    {#each nested as section (section.key)}
      <section>
        <button
          class="section-head"
          aria-expanded={!closed[section.key]}
          onclick={() => (closed[section.key] = !closed[section.key])}
        >
          <span class="twirl"><ChevronRight size={14} /></span>
          {section.kind === "region" ? regionName(lang, section.key) : layerName(lang, section.key)}
        </button>
        {#if !closed[section.key]}
          {#each section.groups as view (view.group.id)}
            <GroupItem {viewer} {view} />
          {/each}
        {/if}
      </section>
    {/each}
    {#if single.length}
      <section class="loose">
        {#each single as view (view.group.id)}
          <GroupItem {viewer} {view} />
        {/each}
      </section>
    {/if}
    {#if viewer.compare}
      <p class="hint">{t(lang, "compareListNote")}</p>
    {:else if viewer.variant === "lite"}
      <p class="hint">{t(lang, "liteListNote")}</p>
    {/if}
  {/if}
</div>

<div class="tray">
  {#if selection.length}
    <div class="tray-head">
      <span>{t(lang, "highlighted")}</span>
      <button class="link" onclick={() => viewer.setHighlight([])}>{t(lang, "clear")}</button>
    </div>
    <div class="chips">
      {#each selection as chip (chip.key)}
        <!-- the whole chip is the button that takes it away -->
        <button
          class="chip"
          aria-label="{t(lang, 'remove')}: {chip.name}"
          title={t(lang, "remove")}
          onclick={() => viewer.toggleHighlight(chip.cells)}
        >
          <i class="lamp all"></i>{chip.name}<X size={12} />
        </button>
      {/each}
    </div>
  {:else}
    <p class="hint">{t(lang, "pickHint")}</p>
  {/if}
</div>
