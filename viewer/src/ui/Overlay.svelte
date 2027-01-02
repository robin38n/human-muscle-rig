<script lang="ts">
  import type { Handle } from "../engine/solver";
  import { partName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { handleColor, isPivot, nearest } from "./joints";

  let { viewer, clear, below }: { viewer: Viewer; clear: number; below: number } = $props();
  let held: number | null = null;
  let hover: { id: string; pane: number } | null = $state(null);

  const name = (h: Handle) => partName(viewer.lang, h.part, h.side);
  const panes = $derived(viewer.screen.panes);
  const split = $derived(viewer.layout !== "one" && panes.length > 1);
  function paneName(i: number) {
    const use = viewer.paneUses[i];
    if (!use?.name) return "";
    const note = use.own ? null : viewer.otherLoading ? "paneLoading" : viewer.otherLacks ? "paneLacks" : null;
    return note ? `${t(viewer.lang, use.name)} · ${t(viewer.lang, note)}` : t(viewer.lang, use.name);
  }
  const columns = $derived(
    viewer.screen.handles.map((at, pane) => {
      const shown = viewer.handles.filter((h) => at[h.id]);
      const middle = shown.reduce((sum, h) => sum + at[h.id][0], 0) / (shown.length || 1);
      return { pane, at, shown, middle };
    }),
  );
  const tags = $derived(
    columns.flatMap(({ pane, shown }) =>
      shown
        .filter((h) => h.id === viewer.handle || (hover?.pane === pane && h.id === hover.id))
        .map((h) => ({ pane, h })),
    ),
  );

  function tagLeft(x: number, pane: number, middle: number) {
    const room = 170;
    const { x: left, width } = panes[pane] ?? { x: 0, width: viewer.canvas.clientWidth };
    if (x < left + room) return false;
    if (x > left + width - room) return true;
    return x < middle - 4;
  }

  const labelLeft = (x: number) => (x === 0 ? clear + 12 : x + 14);
  const labelTop = (y: number) => (y === 0 ? (below ? 12 + below + 8 : 26) : y + 10);

  function down(e: PointerEvent, id: string, pane: number) {
    if (e.button !== 0 || held !== null) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    held = e.pointerId;
    if (e.pointerType === "touch") {
      const stage = viewer.canvas.getBoundingClientRect();
      id = nearest(columns[pane].at, e.clientX - stage.left, e.clientY - stage.top) ?? id;
    }
    viewer.beginDrag(id, pane);
  }
  function move(e: PointerEvent) {
    if (e.pointerId === held) viewer.dragTo(e.clientX, e.clientY);
  }
  function up(e: PointerEvent) {
    if (e.pointerId !== held) return;
    held = null;
    viewer.endDrag();
  }
</script>

<svelte:window onpointerup={up} onpointercancel={up} onlostpointercapture={up} />

<svg class="overlay" aria-hidden="true" oncontextmenu={(e) => e.preventDefault()}>
  {#if split}
    <line
      class="split"
      x1={panes[1].x}
      y1={panes[1].y}
      x2={panes[1].x + (panes[1].x ? 0 : panes[1].width)}
      y2={panes[1].y + (panes[1].x ? panes[1].height : 0)}
    />
  {/if}
  {#each columns as { pane, at, shown } (pane)}
    {#each shown as h (h.id)}
      {const [x, y] = $derived(at[h.id])}
      <g
        class={["handle", { pivot: isPivot(h) }]}
        transform="translate({x} {y})"
        style="--c: {handleColor(h.part)}"
        role="presentation"
        onpointerdown={(e) => down(e, h.id, pane)}
        onpointermove={move}
        onpointerenter={() => (hover = { id: h.id, pane })}
        onpointerleave={() => (hover = hover?.id === h.id && hover.pane === pane ? null : hover)}
      >
        <circle class="hit" r="12" />
        <circle class="rim" r="8" />
        <circle class="dot" r="5.5" />
      </g>
    {/each}
    {#each shown.filter((h) => h.id === viewer.handle) as h (h.id)}
      {const [x, y] = $derived(at[h.id])}
      <circle class="selection" cx={x} cy={y} r="11.5" />
    {/each}
    {#each viewer.screen.marks[pane] ?? [] as p, i (i)}
      <g class="mark" transform="translate({p[0]} {p[1]})">
        <circle class="ring" r="6" />
        <circle class="index" cx="12" cy="-12" r="8" />
        <text x="12" y="-8">{i + 1}</text>
      </g>
    {/each}
  {/each}
</svg>
{#if split}
  {#each panes as p, i (i)}
    <span class="pane-label" style="left: {labelLeft(p.x)}px; top: {labelTop(p.y)}px" aria-hidden="true">
      {paneName(i)}
    </span>
  {/each}
{/if}
{#each tags as { pane, h } (`${pane}/${h.id}`)}
  {const { at, middle } = $derived(columns[pane])}
  {const [x, y] = $derived(at[h.id])}
  <span
    class={["tag", { selected: h.id === viewer.handle, left: tagLeft(x, pane, middle) }]}
    style="left: {x}px; top: {y}px"
    aria-hidden="true"
  >
    {name(h)}
  </span>
{/each}
