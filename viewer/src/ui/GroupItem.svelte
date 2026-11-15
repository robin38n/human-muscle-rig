<script lang="ts">
  import { structureName, type GroupView } from "../selection";
  import type { Viewer } from "../state.svelte";

  let { viewer, view }: { viewer: Viewer; view: GroupView } = $props();
  let open = $state(false);
  const other = $derived(viewer.lang === "en" ? "de" : "en");
  const allOn = $derived(view.cells.length > 0 && view.cells.every((c) => viewer.highlight.has(c)));
</script>

<div class="group">
  <div class="group-head">
    <button class="twirl" title="show structures" onclick={() => (open = !open)}>{open ? "▾" : "▸"}</button>
    <button class="name" class:on={allOn} onclick={() => viewer.toggleHighlight(view.cells)}>
      {view.group.names[viewer.lang] ?? view.group.names.en} ({view.members.length})
    </button>
  </div>
  <ul hidden={!open}>
    {#each view.members as s (s.id)}
      <li>
        <button type="button" class:on={viewer.highlight.has(s.cell)} onclick={() => viewer.toggleHighlight([s.cell])}>
          <span>{structureName(s, viewer.lang)}</span>
          <small>{s.names[other] ?? ""} · <i>{s.names.la ?? ""}</i></small>
        </button>
      </li>
    {/each}
  </ul>
</div>
