<script lang="ts">
  import Pause from "@lucide/svelte/icons/pause";
  import PencilLine from "@lucide/svelte/icons/pencil-line";
  import Play from "@lucide/svelte/icons/play";
  import Plus from "@lucide/svelte/icons/plus";
  import Save from "@lucide/svelte/icons/save";
  import Search from "@lucide/svelte/icons/search";
  import X from "@lucide/svelte/icons/x";
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import type { Origin } from "../state/files";
  import ClipMaker from "./ClipMaker.svelte";
  import { download } from "./download";
  import { listed } from "./lists";
  import OpenFile from "./OpenFile.svelte";
  import { filters, say, setFold } from "./shared.svelte";
  import Shelf from "./Shelf.svelte";
  import { tip } from "./tip";
  import { domId, focusTree, tree } from "./tree";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const name = (key: string) => clipName(lang, key);
  // the clip being made on top, then every clip under where it comes from: the open file, each file of the library,
  // the examples; those the filter leaves
  const clips = $derived(viewer.figure.clips);
  const origins = $derived(viewer.figure.motion.origins.filter((o) => o.clips.length || o.problem));
  const filter = $derived(filters.clips.trim());
  const kept = $derived(new Map(listed(origins, "clips", filter, name).map((g) => [g.id, g.keys])));
  const shownOrigins = $derived(filter ? origins.filter((o) => kept.has(o.id)) : origins);
  const file = $derived(shownOrigins.find((o) => o.id === "file"));
  const shelves = $derived(shownOrigins.filter((o) => o.id !== "file" && o.id !== "examples"));
  const examples = $derived(shownOrigins.find((o) => o.id === "examples"));
  const total = $derived(origins.reduce((n, o) => n + o.clips.length, 0));
  const keysOf = (origin: Origin) => (filter ? (kept.get(origin.id) ?? []) : origin.clips);
  let list: HTMLElement | undefined = $state();
  let search: HTMLInputElement | undefined = $state();
  let problem = $state(""); // why the last file chosen could not be opened

  // the arrow keys only move; Enter, Space and a click play the move, or pause and play the one chosen
  const play = (key: string) => (viewer.figure.clip === key ? viewer.togglePlay() : viewer.selectClip(key));
  const options = {
    onactivate: (id: string, row: HTMLElement) => row.dataset.kind === "clip" && play(id),
    onfold: (id: string, open: boolean) => setFold(id, open),
    onfilter: () => search?.focus(),
  };

  function filterKeys(e: KeyboardEvent) {
    if (e.key === "Escape" || e.key === "ArrowDown") {
      e.preventDefault();
      focusTree(list);
    }
  }

  function save() {
    const { name, text } = viewer.figure.motion.saveFile();
    download(name, text);
    say(t(lang, "saySaved", { name }));
  }
</script>

{#snippet entries(origin: Origin, level = 1)}
  {#each keysOf(origin) as key (key)}
    {@const on = viewer.figure.clip === key}
    {@const why = viewer.figure.failed.clips[key]}
    <!-- the chosen move plays and pauses here as well as in the player -->
    <div
      class="choice"
      role="treeitem"
      aria-level={level}
      data-id={key}
      data-kind="clip"
      data-name={clipName(lang, key)}
      aria-selected={on}
      aria-describedby={why ? domId(`why ${key}`) : undefined}
    >
      {#if on && viewer.playing}
        <Pause size={14} fill="currentColor" strokeWidth={0} />
      {:else}
        <Play size={14} fill="currentColor" strokeWidth={0} />
      {/if}
      {clipName(lang, key)}
      <span class="meta num">{clips[key].duration.toFixed(1)} {t(lang, "seconds")}</span>
    </div>
  {/each}
  {#each keysOf(origin).filter((key) => viewer.figure.failed.clips[key]) as key (key)}
    <p class="hint list-note" id={domId(`why ${key}`)}>
      {t(lang, "cannotPlace", { name: clipName(lang, key), reason: viewer.figure.failed.clips[key] })}
    </p>
  {/each}
{/snippet}

{#if total > 10}
  <div class="search filter">
    <Search size={15} strokeWidth={1.75} />
    <input
      type="search"
      placeholder={t(lang, "filterMoves")}
      aria-label={t(lang, "filterMoves")}
      bind:this={search}
      bind:value={filters.clips}
      onkeydown={filterKeys}
    />
    {#if filters.clips}
      <button
        class="icon-btn"
        aria-label={t(lang, "clearFilter")}
        onclick={() => ((filters.clips = ""), search?.focus())}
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
  {#if viewer.maker.making}
    <ClipMaker {viewer} />
  {/if}
  <div class="choices" role="tree" aria-label={t(lang, "moves")} bind:this={list} use:tree={options}>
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
            id="moves {shelf.id}"
            name={shelf.name}
            count={n}
            label={n === 1 ? t(lang, "moveCountOne") : t(lang, "moveCount", { n })}
            problem={shelf.problem}
            shows={viewer.figure.clip !== null && shelf.clips.includes(viewer.figure.clip) ? viewer.figure.clip : null}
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
      <button class="btn" onclick={() => ((filters.clips = ""), search?.focus())}>{t(lang, "clearFilter")}</button>
    </div>
  {/if}
  <p class="hint">{t(lang, "movesHint")}</p>
  {#if problem}
    <p class="hint file-problem">{problem}</p>
  {/if}
</div>
<div class="tab-foot rows">
  <button class="btn" onclick={() => viewer.maker.makeClip()} use:tip={{ note: t(lang, "newMoveHint") }}>
    <Plus size={15} strokeWidth={1.75} />{t(lang, "newMove")}
  </button>
  <button
    class="btn"
    disabled={!viewer.figure.clip || viewer.figure.clip === viewer.maker.madeKey}
    onclick={() => viewer.maker.makeClip(viewer.figure.clip)}
    use:tip={{ note: t(lang, "editMoveHint") }}
  >
    <PencilLine size={15} strokeWidth={1.75} />{t(lang, "editMove")}
  </button>
  <div class="file-actions">
    <OpenFile {viewer} onproblem={(text) => (problem = text)} />
    <button
      class="btn"
      disabled={!viewer.figure.motion.savable}
      onclick={save}
      use:tip={{ note: t(lang, "saveFileHint") }}
    >
      <Save size={15} strokeWidth={1.75} />{t(lang, "saveFile")}
    </button>
  </div>
</div>
