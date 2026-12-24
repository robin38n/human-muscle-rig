<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import { groupName, type GroupView, litState, pairRows } from "../selection";
  import type { Viewer } from "../state.svelte";
  import { folds } from "./shared.svelte";
  import StructureRow from "./StructureRow.svelte";
  import { domId } from "./tree";

  // A group as a row of Anatomy's tree (ui/tree.ts) at `level`: the chevron opens its structures, which follow it,
  // owned by it for assistive technology; the rest of the row (and Enter) highlights the whole group. Which groups are
  // open is kept (./shared.svelte.ts).
  let { viewer, view, level = 2 }: { viewer: Viewer; view: GroupView; level?: number } = $props();
  const id = $derived(`group ${view.group.id}`);
  const members = $derived(domId(id));
  const open = $derived(!!folds[id]);
  const name = $derived(groupName(view.group, viewer.lang));
  const rows = $derived(pairRows(view.members));
  const lit = $derived(litState(view.cells, viewer.highlight));
  const away = $derived(!viewer.solidOnly && litState(view.cells, viewer.hidden) === "all");
</script>

<div class="group">
  <div
    class="group-head"
    class:lit={lit === "all"}
    class:away
    role="treeitem"
    data-id={id}
    data-name={name}
    data-acts
    data-cells={view.cells.join(",")}
    aria-level={level}
    aria-label="{name}, {rows.length}"
    aria-expanded={open}
    aria-owns={open ? members : undefined}
    aria-checked={lit === "all" ? "true" : lit === "some" ? "mixed" : "false"}
    aria-selected="false"
  >
    <span class="twirl" data-fold><ChevronRight size={14} /></span>
    <span class="row-main">
      <span class="name">{name}</span>
      <span class="count num">{rows.length}</span>
      <i class="lamp {lit}"></i>
    </span>
  </div>
  {#if open}
    <div class="members" role="group" id={members}>
      {#each rows as row (row.key)}
        <StructureRow {viewer} {row} level={level + 1} />
      {/each}
    </div>
  {/if}
</div>
