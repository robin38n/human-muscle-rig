<script lang="ts">
  import { t } from "../i18n";
  import { groupName, type GroupView } from "../selection";
  import type { Viewer } from "../state.svelte";
  import StructureButton from "./StructureButton.svelte";

  let { viewer, view }: { viewer: Viewer; view: GroupView } = $props();
  let open = $state(false);
  const allOn = $derived(view.cells.length > 0 && view.cells.every((c) => viewer.highlight.has(c)));
</script>

<div class="group">
  <div class="group-head">
    <button class="twirl" aria-expanded={open} title={t(viewer.lang, "showStructures")} onclick={() => (open = !open)}
      >{open ? "▼" : "▶"}</button
    >
    <button class="name" class:lit={allOn} aria-pressed={allOn} onclick={() => viewer.toggleHighlight(view.cells)}>
      {groupName(view.group, viewer.lang)} <span class="count">{view.members.length}</span>
    </button>
  </div>
  {#if open}
    <div class="members">
      {#each view.members as s (s.id)}
        <StructureButton {viewer} structure={s} />
      {/each}
    </div>
  {/if}
</div>
