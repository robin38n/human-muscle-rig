<script lang="ts">
  import { layerName, regionName, t } from "../i18n";
  import { chips, groupName, groupViews, search, sections, structureName } from "../selection";
  import type { Viewer } from "../state.svelte";
  import GroupItem from "./GroupItem.svelte";
  import StructureButton from "./StructureButton.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  let query = $state("");
  const lang = $derived(viewer.lang);
  const views = $derived(groupViews(viewer.meta));
  const list = $derived(sections(viewer.meta, views));
  const found = $derived(search(viewer.meta, views, query));
  const selection = $derived(chips(viewer.meta, views, viewer.highlight));
  // body regions start open, the other layers closed
  let closed: Record<string, boolean> = $state({ bones: true, connective: true, shell: true });
</script>

<input class="search" type="search" placeholder={t(lang, "search")} aria-label={t(lang, "search")} bind:value={query} />

{#if selection.length}
  <div class="chips" aria-label={t(lang, "selected")}>
    {#each selection as chip (chip.kind === "group" ? `g:${chip.view.group.id}` : `s:${chip.structure.id}`)}
      {@const name = chip.kind === "group" ? groupName(chip.view.group, lang) : structureName(chip.structure, lang)}
      {@const cells = chip.kind === "group" ? chip.view.cells : [chip.structure.cell]}
      <span class="chip">
        <span class="dot" aria-hidden="true"></span>{name}
        <button class="icon" aria-label="{t(lang, 'remove')}: {name}" onclick={() => viewer.toggleHighlight(cells)}
          >✕</button
        >
      </span>
    {/each}
    <button class="link" onclick={() => viewer.setHighlight([])}>{t(lang, "clear")}</button>
  </div>
{/if}

{#if query.trim()}
  {#each found.groups as view (view.group.id)}
    <GroupItem {viewer} {view} />
  {/each}
  {#each found.structures as s (s.id)}
    <StructureButton {viewer} structure={s} />
  {/each}
  {#if !found.groups.length && !found.structures.length}
    <p class="muted">{t(lang, "noMatches")}</p>
  {/if}
{:else}
  {#each list as section (section.key)}
    <section class="section">
      <button
        class="section-head"
        aria-expanded={!closed[section.key]}
        onclick={() => (closed[section.key] = !closed[section.key])}
      >
        <span class="twirl" aria-hidden="true">{closed[section.key] ? "▶" : "▼"}</span>
        {section.kind === "region" ? regionName(lang, section.key) : layerName(lang, section.key)}
      </button>
      {#if !closed[section.key]}
        {#each section.groups as view (view.group.id)}
          <GroupItem {viewer} {view} />
        {/each}
      {/if}
    </section>
  {/each}
  <p class="muted">{t(lang, "pickHint")}</p>
{/if}
