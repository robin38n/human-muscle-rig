<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import { type Snippet, untrack } from "svelte";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import { folds, setFold } from "./shared.svelte";
  import { domId } from "./tree";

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
    label: string;
    problem: string;
    shows: string | null;
    filtered?: boolean;
    lang: Lang;
    children: Snippet;
  } = $props();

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
