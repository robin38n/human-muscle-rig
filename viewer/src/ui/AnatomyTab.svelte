<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import Search from "@lucide/svelte/icons/search";
  import X from "@lucide/svelte/icons/x";
  import { layerName, regionName, t } from "../i18n";
  import { groupNames, groupViews, searchResults, sections, shownOn } from "../selection";
  import type { Viewer } from "../state.svelte";
  import GroupItem from "./GroupItem.svelte";
  import Highlighted from "./Highlighted.svelte";
  import { phone } from "./phone.svelte";
  import { folds, setFold } from "./shared.svelte";
  import StructureRow from "./StructureRow.svelte";
  import { tip } from "./tip";
  import { domId, focusTree, tree } from "./tree";

  let { viewer }: { viewer: Viewer } = $props();
  let query = $state("");
  const lang = $derived(viewer.lang);
  // what the model drawn shows: structures it lacks are not listed (one that is highlighted stays a chip)
  const meta = $derived(viewer.figure.meta);
  const shown = $derived(shownOn(meta, viewer.figure.shown, viewer.figure.head));
  const views = $derived(groupViews(meta, shown));
  const list = $derived(sections(meta, views));
  // a layer whose only group is the layer itself (tendons, head) is listed as that group
  const nested = $derived(list.filter((s) => s.kind === "region" || s.groups.length > 1));
  const single = $derived(list.filter((s) => s.kind === "layer" && s.groups.length === 1).map((s) => s.groups[0]));
  const found = $derived(searchResults(meta, views, query, shown));
  const owners = $derived(groupNames(views, lang));
  // body regions start open, the bones closed; what is opened and closed is kept (./shared.svelte.ts)
  const isOpen = (key: string) => folds[`section ${key}`] ?? key !== "bones";
  let treeNode: HTMLElement | undefined = $state();
  let search: HTMLInputElement | undefined = $state();

  // a row of the tree (ui/tree.ts) highlights what it stands for, and has the menu of it (ui/StageMenu.svelte): a group, a
  // structure, or a pair's two sides
  const cellsOf = (row?: HTMLElement | null) => row?.dataset.cells?.split(",").map(Number) ?? [];
  const options = {
    onactivate: (_: string, row: HTMLElement) => {
      const cells = cellsOf(row);
      if (cells.length) viewer.toggleHighlight(cells);
    },
    onfold: setFold,
    onfilter: () => search?.focus(),
    ondigit: (e: KeyboardEvent) => viewer.canvas.dispatchEvent(new KeyboardEvent("keydown", e)),
    onmenu: (row: HTMLElement, at: { x: number; y: number }) => {
      const cells = cellsOf(row);
      if (cells.length) viewer.asked = { cells, name: row.dataset.name, from: row, ...at };
      return cells.length > 0;
    },
  };

  // Enter highlights the first result, and the search goes on; Escape clears it, then leaves it
  function searchKeys(e: KeyboardEvent) {
    if (e.key === "Escape" && query) {
      e.preventDefault();
      query = "";
    } else if (e.key === "ArrowDown" || e.key === "Escape") {
      e.preventDefault();
      focusTree(treeNode);
    } else if (e.key === "Enter" && !e.isComposing && query.trim()) {
      const first = cellsOf(treeNode?.querySelector<HTMLElement>("[data-cells]"));
      if (first.length) viewer.setHighlight([...viewer.highlight, ...first]);
    }
  }
</script>

<div class="search">
  <Search size={15} strokeWidth={1.75} />
  <input
    type="search"
    placeholder={t(lang, "search")}
    aria-label={t(lang, "search")}
    bind:this={search}
    bind:value={query}
    onfocus={() => (phone.tall = true)}
    oninput={() => (phone.tall = true)}
    onkeydown={searchKeys}
  />
  {#if query}
    <button
      class="icon-btn"
      aria-label={t(lang, "clearSearch")}
      onclick={() => (query = "")}
      {@attach fromAction(tip, () => t(lang, "clearSearch"))}
    >
      <X size={14} />
    </button>
  {/if}
</div>

<div class="scroll structure-list">
  <div
    class="anatomy-tree"
    role="tree"
    aria-label={t(lang, "anatomy")}
    bind:this={treeNode}
    {@attach fromAction(tree, () => options)}
  >
    {#if query.trim()}
      {#if found.groups.length}
        <div class="found" role="group" aria-labelledby="found-groups">
          <div class="found-head" id="found-groups" aria-hidden="true">
            {t(lang, "foundGroups")}
            <span class="count num">{found.groups.length}</span>
          </div>
          {#each found.groups as view (view.group.id)}
            <GroupItem {viewer} {view} level={1} />
          {/each}
        </div>
      {/if}
      {#if found.rows.length}
        <div class="found" role="group" aria-labelledby="found-rows">
          <div class="found-head" id="found-rows" aria-hidden="true">
            {t(lang, "foundStructures")}
            <span class="count num">{found.rows.length}</span>
          </div>
          {#each found.rows as row (row.key)}
            <StructureRow {viewer} {row} group={owners.get(row.first.id)} level={1} />
          {/each}
        </div>
      {/if}
    {:else}
      {#each nested as section (section.key)}
        {const name = $derived(
          section.kind === "region" ? regionName(lang, section.key) : layerName(lang, section.key),
        )}
        <div class="anatomy-section">
          <div
            class="section-head"
            role="treeitem"
            data-id="section {section.key}"
            data-name={name}
            aria-level={1}
            aria-label={name}
            aria-expanded={isOpen(section.key)}
            aria-owns={isOpen(section.key) ? domId(`section ${section.key}`) : undefined}
            aria-selected="false"
          >
            <span class="twirl"><ChevronRight size={14} /></span>
            {name}
          </div>
          {#if isOpen(section.key)}
            <div class="section-rows" role="group" id={domId(`section ${section.key}`)}>
              {#each section.groups as view (view.group.id)}
                <GroupItem {viewer} {view} />
              {/each}
            </div>
          {/if}
        </div>
      {/each}
      {#if single.length}
        <div class="loose">
          {#each single as view (view.group.id)}
            <GroupItem {viewer} {view} level={1} />
          {/each}
        </div>
      {/if}
    {/if}
  </div>
  {#if query.trim() && !found.groups.length && !found.rows.length}
    <div class="empty">
      <p>{t(lang, "noMatches", { query: query.trim() })}</p>
      <button class="btn" onclick={() => (query = "")}>{t(lang, "clearSearch")}</button>
    </div>
  {:else if !query.trim() && viewer.compare}
    <p class="hint">{t(lang, "compareListNote")}</p>
  {:else if !query.trim() && viewer.figure.variant === "lite"}
    <p class="hint">{t(lang, "liteListNote")}</p>
  {/if}
</div>
<Highlighted {viewer} />
