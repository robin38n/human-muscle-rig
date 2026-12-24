<script lang="ts">
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import ChevronLeft from "@lucide/svelte/icons/chevron-left";
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import ChevronUp from "@lucide/svelte/icons/chevron-up";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { FACES, type Piece, besideOf, cubeTurn, facing, middleOf, nearly, sideOf, straightOn } from "./cube";

  // Which side the figure is seen from, and the way to every other: a piece pressed shows its side, a face the front, an
  // edge or a corner what lies between; the cube dragged turns the figure, and ends on the side of a piece it nearly
  // reached. Where one face is seen straight on, arrows lead to those beside it. For the pointer only: the keyboard and
  // assistive technology have the View menu and the keys of the stage.
  let { viewer }: { viewer: Viewer } = $props();
  const ARROWS = [
    { way: "left", icon: ChevronLeft },
    { way: "right", icon: ChevronRight },
    { way: "up", icon: ChevronUp },
    { way: "down", icon: ChevronDown },
  ] as const;
  const SLIP = 4; // pixels a press may move and still be one
  const REACH = 46; // pixels a drag goes for a turn by one radian: the cube follows the pointer
  const lang = $derived(viewer.lang);
  const side = $derived(viewer.side);
  let over = $state(""); // the piece under the pointer
  let turning = $state(false);
  let press: { x: number; y: number; piece: string } | null = null;

  const pieceAt = (target: EventTarget | null) =>
    target instanceof Element ? (target.closest<HTMLElement>("[data-piece]")?.dataset.piece ?? "") : "";
  const look = (to: { azimuth: number; elevation: number }) => viewer.navigate({ kind: "side", ...to });

  function down(e: PointerEvent) {
    if (e.button !== 0) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    press = { x: e.clientX, y: e.clientY, piece: pieceAt(e.target) };
  }
  function move(e: PointerEvent) {
    if (!press) {
      over = e.pointerType === "touch" ? "" : pieceAt(e.target);
      return;
    }
    const [x, y] = [e.clientX - press.x, e.clientY - press.y];
    if (!turning && Math.hypot(x, y) < SLIP) return;
    if (turning) viewer.navigate({ kind: "orbit", left: x / REACH, up: y / REACH }, false);
    [turning, over] = [true, ""];
    [press.x, press.y] = [e.clientX, e.clientY];
  }
  function up() {
    if (!press) return;
    const piece = turning
      ? nearly(side)
      : press.piece
        ? (press.piece.split(",").map(Number) as unknown as Piece)
        : null;
    [press, turning, over] = [null, false, ""]; // another piece will be under the pointer
    if (piece) look(sideOf(piece, side));
  }
</script>

<div
  class="cube-box"
  class:turning
  aria-hidden="true"
  role="presentation"
  onpointerdown={down}
  onpointermove={move}
  onpointerup={up}
  onpointercancel={() => ([press, turning] = [null, false])}
  onpointerleave={() => (over = "")}
>
  <div class="cube" style="transform: {cubeTurn(side)}">
    {#each FACES as face (face.id)}
      <div class="face" style="--turn: {face.turn}; --lit: {Math.max(facing(middleOf(face), side), 0).toFixed(3)}">
        {#each face.pieces as piece (piece.join())}
          <i data-piece={piece.join()} class:on={over === piece.join()}></i>
        {/each}
        <span>{t(lang, face.label)}</span>
      </div>
    {/each}
  </div>
  {#if straightOn(side) && !turning}
    {#each ARROWS as arrow (arrow.way)}
      <button
        class="cube-arrow {arrow.way}"
        tabindex="-1"
        onpointerdown={(e) => e.stopPropagation()}
        onclick={() => look(besideOf(side, arrow.way))}
      >
        <arrow.icon size={14} strokeWidth={2} />
      </button>
    {/each}
  {/if}
</div>
