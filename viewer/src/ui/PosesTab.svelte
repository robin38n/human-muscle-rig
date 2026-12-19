<script lang="ts">
  import Search from "@lucide/svelte/icons/search";
  import X from "@lucide/svelte/icons/x";
  import { poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import type { Origin } from "../state/files";
  import { listed } from "./lists";
  import OpenFile from "./OpenFile.svelte";
  import { filters, setFold } from "./shared.svelte";
  import Shelf from "./Shelf.svelte";
  import { tip } from "./tip";
  import { domId, focusTree, tree } from "./tree";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const name = (key: string) => poseName(lang, key);
  // every pose under where it comes from: the open file, each file of the library, the examples; those the filter leaves
  const origins = $derived(viewer.figure.motion.origins.filter((o) => o.poses.length || o.problem));
  const filter = $derived(filters.poses.trim());
  const kept = $derived(new Map(listed(origins, "poses", filter, name).map((g) => [g.id, g.keys])));
  const shownOrigins = $derived(filter ? origins.filter((o) => kept.has(o.id)) : origins);
  const file = $derived(shownOrigins.find((o) => o.id === "file"));
  const shelves = $derived(shownOrigins.filter((o) => o.id !== "file" && o.id !== "examples"));
  const examples = $derived(shownOrigins.find((o) => o.id === "examples"));
  const shown = $derived(viewer.figure.clip ? null : viewer.figure.pose);
  const total = $derived(origins.reduce((n, o) => n + o.poses.length, 0));
  const keysOf = (origin: Origin) => (filter ? (kept.get(origin.id) ?? []) : origin.poses);
  let list: HTMLElement | undefined = $state();
  let search: HTMLInputElement | undefined = $state();
  let problem = $state(""); // why the last file chosen could not be opened

  // the arrow keys show the pose they move to (Viewer.pickPose); Enter, Space and a click show it too
  const options = {
    onfocus: (id: string, row: HTMLElement) => row.dataset.kind === "pose" && viewer.pickPose(id),
    onactivate: (id: string, row: HTMLElement) => row.dataset.kind === "pose" && viewer.selectPose(id),
    onfold: (id: string, open: boolean) => setFold(id, open),
    onfilter: () => search?.focus(),
  };

  function filterKeys(e: KeyboardEvent) {
    if (e.key === "Escape" || e.key === "ArrowDown") {
      e.preventDefault();
      focusTree(list);
    }
  }
</script>

{#snippet entries(origin: Origin, level = 1)}
  {#each keysOf(origin) as key (key)}
    {@const why = viewer.figure.failed.poses[key]}
    <div
      class="choice"
      role="treeitem"
      aria-level={level}
      data-id={key}
      data-kind="pose"
      data-name={poseName(lang, key)}
      aria-selected={shown === key}
      aria-busy={viewer.placing === key}
      aria-describedby={why ? domId(`why ${key}`) : undefined}
    >
      {poseName(lang, key)}
      {#if viewer.placing === key}<span class="meta">{t(lang, "placing")}</span>{/if}
    </div>
  {/each}
  {#each keysOf(origin).filter((key) => viewer.figure.failed.poses[key]) as key (key)}
    <p class="hint list-note" id={domId(`why ${key}`)}>
      {t(lang, "cannotPlace", { name: poseName(lang, key), reason: viewer.figure.failed.poses[key] })}
    </p>
  {/each}
  {#if origin.hung.length && !filter}
    <p class="hint list-note">
      {t(lang, "hangNote", { poses: origin.hung.map((key) => poseName(lang, key)).join(", ") })}
    </p>
  {/if}
{/snippet}

{#if total > 10}
  <div class="search filter">
    <Search size={15} strokeWidth={1.75} />
    <input
      type="search"
      placeholder={t(lang, "filterPoses")}
      aria-label={t(lang, "filterPoses")}
      bind:this={search}
      bind:value={filters.poses}
      onkeydown={filterKeys}
    />
    {#if filters.poses}
      <button
        class="icon-btn"
        aria-label={t(lang, "clearFilter")}
        onclick={() => ((filters.poses = ""), search?.focus())}
        use:tip={t(lang, "clearFilter")}
      >
        <X size={14} />
      </button>
    {:else}
      <kbd class="key-hint" aria-hidden="true">/</kbd>
    {/if}
  </div>
{/if}
<div class="scroll">
  <div class="choices" role="tree" aria-label={t(lang, "poses")} bind:this={list} use:tree={options}>
    {#if file}
      <div role="group" aria-label={file.name}>
        <div class="list-head" aria-hidden="true"><span class="file-name">{file.name}</span></div>
        {@render entries(file)}
      </div>
    {/if}
    {#if shelves.length}
      <div role="group" aria-label={t(lang, "library")}>
        <div class="list-head" aria-hidden="true"><span>{t(lang, "library")}</span></div>
        {#each shelves as shelf (shelf.id)}
          {@const n = keysOf(shelf).length}
          <Shelf
            id="poses {shelf.id}"
            name={shelf.name}
            count={n}
            label={n === 1 ? t(lang, "poseCountOne") : t(lang, "poseCount", { n })}
            problem={shelf.problem}
            shows={shown !== null && shelf.poses.includes(shown) ? shown : null}
            filtered={!!filter}
            {lang}
          >
            {@render entries(shelf, 2)}
          </Shelf>
        {/each}
      </div>
    {/if}
    {#if examples}
      <div role="group" aria-label={t(lang, "examples")}>
        {#if file || shelves.length}
          <div class="list-head" aria-hidden="true"><span>{t(lang, "examples")}</span></div>
        {/if}
        {@render entries(examples)}
      </div>
    {/if}
  </div>
  {#if filter && !shownOrigins.length}
    <div class="empty">
      <p>{t(lang, "noMatches", { query: filter })}</p>
      <button class="btn" onclick={() => ((filters.poses = ""), search?.focus())}>{t(lang, "clearFilter")}</button>
    </div>
  {/if}
  {#if problem}
    <p class="hint file-problem">{problem}</p>
  {/if}
</div>
<div class="tab-foot">
  <OpenFile {viewer} onproblem={(text) => (problem = text)} />
</div>
