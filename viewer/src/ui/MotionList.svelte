<script lang="ts" module>
  import { fromAction } from "svelte/attachments";
  import { clipName, poseName } from "../i18n";

  // The words of the two lists; `word` also leads the ids under which a list's open files are kept over a reload.
  const KINDS = {
    poses: {
      entry: "pose",
      name: poseName,
      word: "poses",
      filter: "filterPoses",
      one: "poseCountOne",
      many: "poseCount",
    },
    clips: {
      entry: "clip",
      name: clipName,
      word: "moves",
      filter: "filterMoves",
      one: "moveCountOne",
      many: "moveCount",
    },
  } as const;
</script>

<script lang="ts">
  import Search from "@lucide/svelte/icons/search";
  import X from "@lucide/svelte/icons/x";
  import { type Snippet, tick, untrack } from "svelte";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import type { Origin } from "../state/files";
  import { shelved } from "./lists";
  import { phone } from "./phone.svelte";
  import { filters, library as shelf, setFold } from "./shared.svelte";
  import Shelf from "./Shelf.svelte";
  import { tip } from "./tip";
  import { domId, focusTree, tree } from "./tree";

  // The list of poses or of moves: its filter, and every entry under where it comes from: the open file, each file of
  // the library, the examples.
  let {
    viewer,
    kind,
    shown,
    problem,
    onactivate,
    onfocus,
    row,
    note,
    above,
    below,
  }: {
    viewer: Viewer;
    kind: "poses" | "clips";
    shown: string | null;
    problem: string;
    onactivate: (key: string) => void;
    onfocus?: (key: string) => void;
    row: Snippet<[string]>;
    /** What is said under an origin's entries while the list is not filtered. */
    note?: Snippet<[Origin]>;
    above?: Snippet;
    below?: Snippet;
  } = $props();
  const lang = $derived(viewer.lang);
  const words = $derived(KINDS[kind]);
  const name = (key: string) => words.name(lang, key);
  const origins = $derived(viewer.figure.motion.origins.filter((o) => o[kind].length || o.problem));
  const filter = $derived(filters[kind].trim());
  const {
    shown: shownOrigins,
    file,
    shelves,
    examples,
    total,
    keysOf,
  } = $derived(shelved(origins, kind, filter, name));
  let list: HTMLElement | undefined = $state();
  let search: HTMLInputElement | undefined = $state();
  $effect(() => {
    const listed = setTimeout(() => void viewer.expectEquipment(), 50); // the list shows first
    return () => clearTimeout(listed);
  });
  const library = $derived(viewer.figure.missing.library); // while it is on its way, or cannot come
  // the whole list waits for it, so that no row moves from under the pointer
  const waits = $derived(library && !library.problem && !shelf.left);
  $effect(() => void untrack(() => viewer.figure.bring("library")).catch(() => {})); // tried again where it could not

  // what a step on the stage shows is in the list's sight: the list alone scrolls, as the page may hold the figure
  let last = untrack(() => shown);
  $effect(() => {
    if (shown === last) return;
    last = shown;
    void tick().then(() => {
      const row = list?.querySelector('[aria-selected="true"]')?.getBoundingClientRect();
      const pane = list?.parentElement;
      if (!row || !pane) return;
      const { top, bottom } = pane.getBoundingClientRect();
      pane.scrollTop += Math.min(0, row.top - top - 6) || Math.max(0, row.bottom - bottom + 6);
    });
  });

  const options = {
    onfocus: (id: string, row: HTMLElement) => row.dataset.kind === words.entry && onfocus?.(id),
    onactivate: (id: string, row: HTMLElement) => row.dataset.kind === words.entry && onactivate(id),
    onfold: setFold,
    onfilter: () => search?.focus(),
    ondigit: (e: KeyboardEvent) => viewer.canvas.dispatchEvent(new KeyboardEvent("keydown", e)),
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
    {const why = $derived(viewer.figure.failed[kind][key])}
    <div
      class="choice"
      role="treeitem"
      aria-level={level}
      data-id={key}
      data-kind={words.entry}
      data-name={name(key)}
      aria-selected={shown === key}
      aria-busy={kind === "poses" ? viewer.figure.placing === key : undefined}
      aria-describedby={why ? domId(`why ${key}`) : undefined}
    >
      {@render row(key)}
    </div>
  {/each}
  {#each keysOf(origin).filter((key) => viewer.figure.failed[kind][key]) as key (key)}
    <p class="hint list-note" id={domId(`why ${key}`)}>
      {t(lang, "cannotPlace", { name: name(key), reason: viewer.figure.failed[kind][key] })}
    </p>
  {/each}
  {#if !filter}
    {@render note?.(origin)}
  {/if}
{/snippet}

{#if total > 10 && !waits}
  <div class="search filter">
    <Search size={15} strokeWidth={1.75} />
    <input
      type="search"
      placeholder={t(lang, words.filter)}
      aria-label={t(lang, words.filter)}
      bind:this={search}
      bind:value={filters[kind]}
      onfocus={() => (phone.tall = true)}
      onkeydown={filterKeys}
    />
    {#if filters[kind]}
      <button
        class="icon-btn"
        aria-label={t(lang, "clearFilter")}
        onclick={() => ((filters[kind] = ""), search?.focus())}
        {@attach fromAction(tip, () => t(lang, "clearFilter"))}
      >
        <X size={14} />
      </button>
    {:else}
      <kbd class="key-hint" aria-hidden="true">/</kbd>
    {/if}
  </div>
{/if}
<div class="scroll">
  {@render above?.()}
  <div
    class="choices"
    role="tree"
    aria-label={t(lang, words.word)}
    bind:this={list}
    {@attach fromAction(tree, () => options)}
  >
    {#if file}
      <div role="group" aria-label={file.name}>
        <div class="list-head" aria-hidden="true"><span class="file-name">{file.name}</span></div>
        {@render entries(file)}
      </div>
    {/if}
    {#if shelves.length || (library && !filter)}
      <div role="group" aria-label={t(lang, "library")} aria-busy={library && !library.problem}>
        {#if !waits}
          <div class="list-head" aria-hidden="true"><span>{t(lang, "library")}</span></div>
        {/if}
        {#each waits ? [] : shelves as shelf (shelf.id)}
          {const n = $derived(keysOf(shelf).length)}
          <Shelf
            id="{words.word} {shelf.id}"
            name={shelf.name}
            count={n}
            label={n === 1 ? t(lang, words.one) : t(lang, words.many, { n })}
            problem={shelf.problem}
            shows={shown !== null && shelf[kind].includes(shown) ? shown : null}
            filtered={!!filter}
            {lang}
          >
            {@render entries(shelf, 2)}
          </Shelf>
        {/each}
        {#if library && !filter}
          <p class="hint list-note">
            {library.problem ? t(lang, "cannotShow", { reason: library.problem }) : t(lang, "placing")}
          </p>
        {/if}
      </div>
    {/if}
    {#if examples && !waits}
      <div role="group" aria-label={t(lang, "examples")}>
        {#if file || shelves.length || library}
          <div class="list-head" aria-hidden="true"><span>{t(lang, "examples")}</span></div>
        {/if}
        {@render entries(examples)}
      </div>
    {/if}
  </div>
  {#if filter && !shownOrigins.length}
    <div class="empty">
      <p>{t(lang, "noMatches", { query: filter })}</p>
      <button class="btn" onclick={() => ((filters[kind] = ""), search?.focus())}>{t(lang, "clearFilter")}</button>
    </div>
  {/if}
  {@render below?.()}
  {#if problem}
    <p class="hint file-problem">{problem}</p>
  {/if}
</div>
