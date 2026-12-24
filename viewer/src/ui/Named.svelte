<script lang="ts">
  import { structureName } from "../selection";
  import type { Viewer } from "../state.svelte";

  // The name of what lies under the pointer, beside it, once that rests on the figure (Viewer.pointed): in the language of
  // the page, and in Latin where that is another. For the pointer only: a structure is picked by name in Anatomy.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const at = $derived(viewer.asked ? null : viewer.pointed);
  const named = $derived(at && viewer.figure.named(at.cell));
  const stage = $derived(at ? viewer.canvas.getBoundingClientRect() : null);
  const name = $derived(named ? structureName(named, lang) : "");
</script>

{#if at && named && stage}
  {@const [x, y] = [at.x - stage.left, at.y - stage.top]}
  <div
    class="named"
    class:left={x > stage.width - 260}
    class:above={y > stage.height - 72}
    style="left: {x}px; top: {y}px"
    aria-hidden="true"
  >
    <span>
      {#if viewer.highlight.has(at.cell)}<i class="lamp all"></i>{/if}{name}
    </span>
    {#if named.names.la && !name.toLowerCase().startsWith(named.names.la.toLowerCase())}
      <small lang="la">{named.names.la}</small>
    {/if}
  </div>
{/if}
