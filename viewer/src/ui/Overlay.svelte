<script lang="ts">
  import { partName } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  let dragging = false;

  function down(e: PointerEvent, id: string) {
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    dragging = true;
    viewer.beginDrag(id);
  }
  function move(e: PointerEvent) {
    if (dragging) viewer.dragTo(e.clientX, e.clientY);
  }
  function up() {
    if (!dragging) return;
    dragging = false;
    viewer.endDrag();
  }
</script>

<svg class="overlay" aria-hidden={!viewer.editing}>
  {#each viewer.handles as h (h.id)}
    {@const p = viewer.screen.handles[h.id]}
    {#if p}
      <circle
        class="handle"
        class:selected={viewer.handle === h.id}
        class:fixed={!h.drag.length}
        cx={p[0]}
        cy={p[1]}
        r="7"
        role="button"
        tabindex="-1"
        aria-label={partName(viewer.lang, h.part, h.side)}
        onpointerdown={(e) => down(e, h.id)}
        onpointermove={move}
        onpointerup={up}
        onpointercancel={up}
      >
        <title>{partName(viewer.lang, h.part, h.side)}</title>
      </circle>
    {/if}
  {/each}
  {#each viewer.screen.marks as p, i (i)}
    <g class="mark">
      <circle cx={p[0]} cy={p[1]} r="5" />
      <text x={p[0] + 8} y={p[1] - 8}>{i + 1}</text>
    </g>
  {/each}
</svg>
