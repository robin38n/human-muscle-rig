<script lang="ts">
  import type { Structure } from "../engine/meta";
  import { structureName } from "../selection";
  import type { Viewer } from "../state.svelte";

  let { viewer, structure }: { viewer: Viewer; structure: Structure } = $props();
  const lit = $derived(viewer.highlight.has(structure.cell));
  const other = $derived(viewer.lang === "en" ? "de" : "en");
</script>

<button class="structure" class:lit aria-pressed={lit} onclick={() => viewer.toggleHighlight([structure.cell])}>
  <span>{structureName(structure, viewer.lang)}</span>
  <small>{structure.names[other] ?? ""} · <i>{structure.names.la ?? ""}</i></small>
</button>
