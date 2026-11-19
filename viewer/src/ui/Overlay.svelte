<script lang="ts">
  import type { Handle } from "../engine/solver";
  import { partName } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { handleColor, isPivot } from "./joints";

  let { viewer }: { viewer: Viewer } = $props();
  let dragging = false;
  let hover: string | null = $state(null);

  const shown = $derived(viewer.handles.filter((h) => viewer.screen.handles[h.id]));
  const selected = $derived(shown.find((h) => h.id === viewer.handle));
  // name tags: the selected handle keeps its own, the one under the pointer shows it meanwhile
  const tags = $derived(shown.filter((h) => h.id === viewer.handle || h.id === hover));
  const name = (h: Handle) => partName(viewer.lang, h.part, h.side);

  // A tag sits on the outer side of the figure, where it covers no other handle, unless the edge is near.
  const middle = $derived(shown.reduce((sum, h) => sum + viewer.screen.handles[h.id][0], 0) / (shown.length || 1));
  function tagLeft(x: number) {
    const room = 170;
    if (x < room) return false;
    if (x > viewer.canvas.clientWidth - room) return true;
    return x < middle - 4;
  }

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

<!-- The handles keep their order while one is dragged: moving its element would end the pointer capture. -->
<svg class="overlay" aria-hidden={!viewer.editing}>
  {#each shown as h (h.id)}
    {@const [x, y] = viewer.screen.handles[h.id]}
    <g
      class="handle"
      class:pivot={isPivot(h)}
      transform="translate({x} {y})"
      style="--c: {handleColor(h.part)}"
      role="button"
      tabindex="-1"
      aria-label={name(h)}
      onpointerdown={(e) => down(e, h.id)}
      onpointermove={move}
      onpointerup={up}
      onpointercancel={up}
      onpointerenter={() => (hover = h.id)}
      onpointerleave={() => (hover = hover === h.id ? null : hover)}
    >
      <circle class="hit" r="12" />
      <circle class="rim" r="8" />
      <circle class="dot" r="5.5" />
    </g>
  {/each}
  {#if selected}
    {@const [x, y] = viewer.screen.handles[selected.id]}
    <circle class="selection" cx={x} cy={y} r="11.5" />
  {/if}
  {#each viewer.screen.marks as p, i (i)}
    <!-- a ring around the point, its number beside it as in the list of the Debug tab -->
    <g class="mark" transform="translate({p[0]} {p[1]})">
      <circle class="ring" r="6" />
      <circle class="index" cx="12" cy="-12" r="8" />
      <text x="12" y="-8">{i + 1}</text>
    </g>
  {/each}
</svg>
{#each tags as h (h.id)}
  {@const [x, y] = viewer.screen.handles[h.id]}
  <span
    class="tag"
    class:selected={h.id === viewer.handle}
    class:left={tagLeft(x)}
    style="left: {x}px; top: {y}px"
    aria-hidden="true"
  >
    {name(h)}
  </span>
{/each}
