<script lang="ts">
  import { litState, plainName, type Row, structureName } from "../selection";
  import type { Viewer } from "../state.svelte";

  // A structure, or a pair with a button for each side. Clicking the name takes both sides.
  // `group` names the group it belongs to, for rows listed outside their group (search results).
  let { viewer, row, group }: { viewer: Viewer; row: Row; group?: string } = $props();
  const lang = $derived(viewer.lang);
  const name = $derived(plainName(row.first, lang));
  const latin = $derived(row.first.names.la);
  const other = $derived(row.first.names[lang === "en" ? "de" : "en"]);
  const lit = $derived(litState(row.cells, viewer.highlight));
  const sides = $derived([row.right, row.left].filter((s) => s !== undefined));
</script>

<div class="structure" class:lit={lit !== "none"}>
  <button
    class="row-main"
    title={other}
    aria-pressed={lit === "all" ? "true" : lit === "some" ? "mixed" : "false"}
    onclick={() => viewer.toggleHighlight(row.cells)}
  >
    <span class="names">
      <span class="name">{name}</span>
      {#if group}
        <span class="group-of">{group}</span>
      {/if}
      {#if latin && latin.toLowerCase() !== name.toLowerCase()}
        <span class="latin" lang="la">{latin}</span>
      {/if}
    </span>
    {#if !sides.length}
      <i class="lamp {lit}"></i>
    {/if}
  </button>
  {#each sides as s (s.id)}
    {@const on = viewer.highlight.has(s.cell)}
    <button
      class="side"
      class:lit={on}
      aria-pressed={on}
      aria-label={structureName(s, lang)}
      title={structureName(s, lang)}
      onclick={() => viewer.toggleHighlight([s.cell])}
    >
      {s.side === "right" ? "R" : "L"}
    </button>
  {/each}
</div>
