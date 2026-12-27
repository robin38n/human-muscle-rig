<script lang="ts">
  import { slipOf } from "../engine/stage";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { type End, REACH, endAt, endsFrom, pressed, settled } from "./axes";

  // The model's axes as the camera sees them, and a way to every side: a knob pressed shows the figure from that end, the
  // one that points at the viewer already from the other; the axes dragged turn the figure, and end on an axis they nearly
  // reached. For the pointer only: the keyboard and assistive technology have the View menu and the keys of the stage.
  let { viewer }: { viewer: Viewer } = $props();
  const FINGER = 18; // pixels round the middle of a knob that are its own to a finger,
  const MOUSE = 12; // and to a mouse
  const ends = $derived(endsFrom(viewer.side));
  let pointer = $state.raw<{ x: number; y: number; room: number } | null>(null); // while nothing is pressed
  const over = $derived(pointer && endAt(ends, pointer));
  let turning = $state(false);
  let press: { id: number; x: number; y: number; end: End | undefined } | null = null;

  function place(e: PointerEvent) {
    const { left, top, width, height } = (e.currentTarget as Element).getBoundingClientRect();
    const room = e.pointerType === "touch" ? FINGER : MOUSE;
    return { x: e.clientX - left - width / 2, y: e.clientY - top - height / 2, room };
  }
  function down(e: PointerEvent) {
    if (e.button !== 0 || press) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    press = { id: e.pointerId, x: e.clientX, y: e.clientY, end: endAt(ends, place(e)) };
  }
  function move(e: PointerEvent) {
    if (!press) {
      pointer = e.pointerType === "touch" ? null : place(e);
      return;
    }
    if (e.pointerId !== press.id) return;
    const [x, y] = [e.clientX - press.x, e.clientY - press.y];
    if (!turning && Math.hypot(x, y) < slipOf(e)) return;
    if (turning) viewer.navigate({ kind: "orbit", left: x / REACH, up: y / REACH }, false);
    [turning, pointer] = [true, null];
    [press.x, press.y] = [e.clientX, e.clientY];
  }
  function up(e: PointerEvent) {
    if (e.pointerId !== press?.id) return;
    const to = turning ? settled(viewer.side) : press.end && pressed(press.end, viewer.side);
    [press, turning, pointer] = [null, false, null]; // another knob will be under the pointer
    if (to) viewer.navigate({ kind: "side", ...to });
  }
</script>

<div
  class={["view-axes", { turning, over }]}
  aria-hidden="true"
  role="presentation"
  onpointerdown={down}
  onpointermove={move}
  onpointerup={up}
  onpointercancel={() => ([press, turning] = [null, false])}
  onpointerleave={() => (pointer = null)}
>
  <svg viewBox="-48 -48 96 96">
    {#each ends as end (end.side)}
      {const pointed = $derived(end.side === over?.side)}
      {const away = $derived(pointed ? 0 : end.away)}
      {const lettered = $derived(end.way > 0 || pointed)}
      {const size = $derived(pointed ? 11 : lettered ? 9.5 : 5.5)}
      <g class="axis-{end.axis}" transform="translate({end.x} {end.y})" style="--away: {away * 100}%">
        <circle class="gap" r={size + 1.5} />
        {#if end.way > 0}<line x1={-end.x} y1={-end.y} stroke-width={2 - 0.75 * away} />{/if}
        <circle class={["knob", end.side, { lettered }]} r={size - 0.75} />
        {#if lettered}<text dy="0.35em">{end.way > 0 ? "" : "−"}{end.axis.toUpperCase()}</text>{/if}
      </g>
    {/each}
  </svg>
  {#if over}
    <span class="rail-label" style="top: calc(50% + {over.y}px)">{t(viewer.lang, over.label)}</span>
  {/if}
</div>
