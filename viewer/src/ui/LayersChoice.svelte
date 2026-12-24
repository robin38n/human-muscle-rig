<script lang="ts">
  import { choicesOf } from "../engine/meta";
  import { layerName } from "../i18n";
  import type { Viewer } from "../state.svelte";

  // Which layers of the figure are drawn.
  let { viewer }: { viewer: Viewer } = $props();
</script>

{#each choicesOf(viewer.figure.meta) as l (l.id)}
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
