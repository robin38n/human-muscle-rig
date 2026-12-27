<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import EyeOff from "@lucide/svelte/icons/eye-off";
  import { t } from "../i18n";
  import { litState, plainName, type Row, structureName } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { tip } from "./tip";

  // A structure, or a pair with a button for each side, as a row of Anatomy's tree (ui/tree.ts) at `level`: the name
  // (and Enter) takes both sides, Right goes on to the side buttons. Its name for assistive technology is what it shows.
  // `group` names the group it belongs to, for rows listed outside their group (search results). Its name in the other
  // language is its hint.
  let { viewer, row, group, level = 3 }: { viewer: Viewer; row: Row; group?: string; level?: number } = $props();
  const lang = $derived(viewer.lang);
  const name = $derived(plainName(row.first, lang));
  const latin = $derived(row.first.names.la);
  const other = $derived(row.first.names[lang === "en" ? "de" : "en"]);
  const lit = $derived(litState(row.cells, viewer.highlight));
  const away = $derived(!viewer.solidOnly && litState(row.cells, viewer.hidden) !== "none"); // taken away, or one side
  const sides = $derived([row.right, row.left].filter((s) => s !== undefined));
  const id = $derived(`row ${row.key}`);
</script>

<div
  class={["structure", { lit: lit !== "none", away }]}
  role="treeitem"
  data-id={id}
  data-name={name}
  data-cells={row.cells.join(",")}
  aria-level={level}
  aria-checked={lit === "all" ? "true" : lit === "some" ? "mixed" : "false"}
  aria-selected="false"
  {@attach fromAction(tip, () => ({ note: other }))}
>
  <span class="row-main">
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
  </span>
  {#if away}
    <button
      class="icon-btn"
      data-cell={id}
      tabindex="-1"
      aria-label="{t(lang, 'showIt')}: {name}"
      onclick={() => viewer.showAgain(row.cells)}
      {@attach fromAction(tip, () => t(lang, "showIt"))}
    >
      <EyeOff size={14} strokeWidth={1.75} />
    </button>
  {/if}
  {#each sides as s (s.id)}
    {const on = $derived(viewer.highlight.has(s.cell))}
    {const label = $derived(structureName(s, lang))}
    {const letter = $derived(s.side === "right" ? "R" : "L")}
    <button
      class={["side", { lit: on }]}
      data-cell={id}
      tabindex="-1"
      aria-pressed={on}
      aria-label="{letter}, {label}"
      onclick={() => viewer.toggleHighlight([s.cell])}
    >
      {letter}
    </button>
  {/each}
</div>
