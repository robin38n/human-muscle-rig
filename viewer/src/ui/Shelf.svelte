<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import { type Snippet, untrack } from "svelte";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import { folds, setFold } from "./shared.svelte";
  import { domId } from "./tree";

  // A file of the library in a list of poses or moves, a row of the list's tree (ui/tree.ts): its name and how many it
  // has, folded until opened, and open while the list's filter leaves some of it (`filtered`). Its rows follow it, owned
  // by it for assistive technology. One that cannot be shown says why. Which are open is kept over a visit to another
  // tab and a reload (./shared.svelte.ts). `shows` is the pose or move shown where it is one of the file's own.
  let {
    id,
    name,
    count,
    label,
    problem,
    shows,
    filtered = false,
    lang,
    children,
  }: {
    id: string;
    name: string;
    count: number;
    label: string; // the count in words, for assistive technology: "8 moves"
    problem: string;
    shows: string | null;
    filtered?: boolean;
    lang: Lang;
    children: Snippet;
  } = $props();

  // what comes to be shown opens the file it comes from (a state rebuilt, a pose taken over in Joints, a step on the
  // stage); folded by hand after that, the file stays folded until another of its own shows, a move that plays too
  $effect(() => {
    if (shows !== null) untrack(() => setFold(id, true));
  });
  const open = $derived(filtered || !!folds[id]);
  const rows = $derived(domId(id));
</script>

<div class="shelf">
  {#if problem}
    {const why = $derived(t(lang, "cannotShow", { reason: problem }))}
    <div
      class="shelf-head flat"
      role="treeitem"
      data-id={id}
      data-name={name}
      aria-level={1}
      aria-selected="false"
      aria-label="{name}: {why}"
    >
      <span class="name">{name}</span>
    </div>
    <p class="hint list-note">{why}</p>
  {:else}
    <div
      class="shelf-head"
      role="treeitem"
      data-id={id}
      data-name={name}
      aria-level={1}
      aria-selected="false"
      aria-expanded={open}
      aria-owns={open ? rows : undefined}
      aria-label="{name}, {label}"
    >
      <span class="twirl"><ChevronRight size={14} /></span>
      <span class="name">{name}</span>
      <span class="count num">{count}</span>
    </div>
    {#if open}
      <div class="shelf-rows" role="group" id={rows}>
        {@render children()}
      </div>
    {/if}
  {/if}
</div>
