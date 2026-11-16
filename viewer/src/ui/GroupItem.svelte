<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import { t } from "../i18n";
  import { groupName, type GroupView, litState, pairRows } from "../selection";
  import type { Viewer } from "../state.svelte";
  import StructureRow from "./StructureRow.svelte";

  let { viewer, view }: { viewer: Viewer; view: GroupView } = $props();
  let open = $state(false);
  const name = $derived(groupName(view.group, viewer.lang));
  const rows = $derived(pairRows(view.members));
  const lit = $derived(litState(view.cells, viewer.highlight));
</script>

<div class="group">
  <div class="group-head" class:lit={lit === "all"}>
    <button
      class="twirl"
      aria-expanded={open}
      aria-label="{t(viewer.lang, 'showStructures')}: {name}"
      title={t(viewer.lang, "showStructures")}
      onclick={() => (open = !open)}
    >
      <ChevronRight size={14} />
    </button>
    <button
      class="row-main"
      aria-pressed={lit === "all" ? "true" : lit === "some" ? "mixed" : "false"}
      onclick={() => viewer.toggleHighlight(view.cells)}
    >
      <span class="name">{name}</span>
      <span class="count num">{rows.length}</span>
      <i class="lamp {lit}"></i>
    </button>
  </div>
  {#if open}
    <div class="members">
      {#each rows as row (row.key)}
        <StructureRow {viewer} {row} />
      {/each}
    </div>
  {/if}
</div>
