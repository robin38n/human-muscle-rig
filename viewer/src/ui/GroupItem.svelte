<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import { groupName, type GroupView, litState, pairRows } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { folds } from "./shared.svelte";
  import StructureRow from "./StructureRow.svelte";

  // A group as a row of Anatomy's tree (ui/tree.ts): the chevron opens its structures, the rest of the row (and Enter)
  // highlights the whole group. Which groups are open is kept (./shared.svelte.ts).
  let { viewer, view }: { viewer: Viewer; view: GroupView } = $props();
  const id = $derived(`group ${view.group.id}`);
  const open = $derived(!!folds[id]);
  const name = $derived(groupName(view.group, viewer.lang));
  const rows = $derived(pairRows(view.members));
  const lit = $derived(litState(view.cells, viewer.highlight));
</script>

<div
  class="group"
  role="treeitem"
  data-id={id}
  data-name={name}
  data-acts
  data-cells={view.cells.join(",")}
  aria-label="{name}, {rows.length}"
  aria-expanded={open}
  aria-checked={lit === "all" ? "true" : lit === "some" ? "mixed" : "false"}
  aria-selected="false"
>
  <div class="group-head" class:lit={lit === "all"}>
    <span class="twirl" data-fold><ChevronRight size={14} /></span>
    <span class="row-main">
      <span class="name">{name}</span>
      <span class="count num">{rows.length}</span>
      <i class="lamp {lit}"></i>
    </span>
  </div>
  {#if open}
    <div class="members" role="group">
      {#each rows as row (row.key)}
        <StructureRow {viewer} {row} />
      {/each}
    </div>
  {/if}
</div>
