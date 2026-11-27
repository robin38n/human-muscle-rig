<script lang="ts" module>
  // which files of the library are open, by list: kept over a visit to another tab
  const open = $state<Record<string, boolean>>({});
</script>

<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import type { Snippet } from "svelte";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";

  // A file of the library in a list of poses or moves: its name and how many it has, folded until opened. One that
  // cannot be shown says why.
  let {
    id,
    name,
    count,
    problem,
    shows,
    lang,
    children,
  }: { id: string; name: string; count: number; problem: string; shows: boolean; lang: Lang; children: Snippet } =
    $props();

  // what is shown opens the file it comes from (a state rebuilt, a pose taken over in Joints)
  $effect(() => {
    if (shows) open[id] = true;
  });
</script>

<div class="shelf">
  {#if problem}
    <div class="shelf-head"><span class="name" title={name}>{name}</span></div>
    <p class="hint list-note">{t(lang, "cannotShow", { reason: problem })}</p>
  {:else}
    <button class="shelf-head" aria-expanded={!!open[id]} title={name} onclick={() => (open[id] = !open[id])}>
      <span class="twirl"><ChevronRight size={14} /></span>
      <span class="name">{name}</span>
      <span class="count num">{count}</span>
    </button>
    {#if open[id]}
      {@render children()}
    {/if}
  {/if}
</div>
