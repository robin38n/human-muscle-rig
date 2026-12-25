<script lang="ts">
  import { layerName } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Absent from "./Absent.svelte";

  // Which layers of the figure are drawn.
  let { viewer }: { viewer: Viewer } = $props();
</script>

{#each viewer.figure.meta.layers as l (l.id)}
  <label class="option">
    <input
      class="check"
      type="checkbox"
      checked={viewer.layers[l.id]}
      disabled={viewer.solidOnly}
      onchange={(e) => viewer.setLayers({ [l.id]: e.currentTarget.checked })}
    />
    {layerName(viewer.lang, l.id)}
  </label>
{/each}
<Absent {viewer} part="cover" />
