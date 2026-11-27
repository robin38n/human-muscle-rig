<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import type { Snippet } from "svelte";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import { folds, setFold } from "./shared.svelte";

  // A file of the library in a list of poses or moves, a row of the list's tree (ui/tree.ts): its name and how many it
  // has, folded until opened, and open while the list's filter leaves some of it (`filtered`). One that cannot be shown
  // says why. Which are open is kept over a visit to another tab and a reload (./shared.svelte.ts).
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
    shows: boolean;
    filtered?: boolean;
    lang: Lang;
    children: Snippet;
  } = $props();

  // what is shown opens the file it comes from (a state rebuilt, a pose taken over in Joints, a step on the stage)
  $effect(() => {
    if (shows) setFold(id, true);
  });
  const open = $derived(filtered || !!folds[id]);
</script>

{#if problem}
  {@const why = t(lang, "cannotShow", { reason: problem })}
  <div class="shelf" role="treeitem" data-id={id} data-name={name} aria-selected="false" aria-label="{name}: {why}">
    <div class="shelf-head flat"><span class="name" title={name}>{name}</span></div>
    <p class="hint list-note">{why}</p>
  </div>
{:else}
  <div
    class="shelf"
    role="treeitem"
    data-id={id}
    data-name={name}
    aria-selected="false"
    aria-expanded={open}
    aria-label="{name}, {label}"
  >
    <div class="shelf-head" title={name}>
      <span class="twirl"><ChevronRight size={14} /></span>
      <span class="name">{name}</span>
      <span class="count num">{count}</span>
    </div>
    {#if open}
      <div class="shelf-rows" role="group">
        {@render children()}
      </div>
    {/if}
  </div>
{/if}
