<script lang="ts" module>
  // which groups of the joint panel are open: kept for every joint, and over a visit to another tab
  const open = $state({ rotations: true, position: true, holds: false });
</script>

<script lang="ts">
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import X from "@lucide/svelte/icons/x";
  import type { Handle } from "../engine/solver";
  import { partName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import CopyButton from "./CopyButton.svelte";
  import JointGlyph from "./JointGlyph.svelte";
  import JointHolds from "./JointHolds.svelte";
  import JointPosition from "./JointPosition.svelte";
  import JointSliders from "./JointSliders.svelte";
  import { handleColor, isPivot, jointRows } from "./joints";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const rows = $derived(jointRows(viewer.handles));
  const handle = $derived(viewer.handles.find((h) => h.id === viewer.handle));
  let fallback = $state("");

  const toggle = (h: Handle) => (viewer.handle = viewer.handle === h.id ? null : h.id);

  // A joint moved on the figure is about where it goes, so its position comes into view; another joint
  // starts at the top of its panel.
  let inspector: HTMLElement | undefined = $state();
  let position: HTMLElement | undefined = $state();
  let shown: string | null = null;
  let scrolled = $state(false);
  $effect(() => {
    const id = viewer.handle;
    if (viewer.dragging) position?.scrollIntoView({ block: "nearest" });
    else if (id !== shown && inspector) inspector.scrollTop = 0;
    shown = id;
  });
</script>

<div class="scroll fit">
  <p class="hint">{t(lang, "editHint")}</p>
  {#if viewer.holds}
    <div class="held">
      <p class="hint">{t(lang, "holdsNote")}</p>
      <button class="btn" title={t(lang, "letGoHint")} onclick={() => viewer.letGo()}>{t(lang, "letGo")}</button>
    </div>
  {/if}

  <!-- the legend of the handle colours, and the way to a joint without aiming at its handle -->
  <ul class="legend">
    {#each rows as row (row.part)}
      {@const sides = [row.right, row.left].filter((h) => h !== undefined)}
      <li class:on={[row.mid, ...sides].some((h) => h?.id === viewer.handle)}>
        {#if row.mid}
          {@const h = row.mid}
          <button class="row-main" aria-pressed={viewer.handle === h.id} onclick={() => toggle(h)}>
            <JointGlyph color={row.color} pivot={row.pivot} />
            {partName(lang, row.part)}
          </button>
        {:else}
          <!-- the name takes the right side first, then the other one -->
          <button
            class="row-main"
            tabindex="-1"
            onclick={() => (viewer.handle = (sides.find((h) => h.id !== viewer.handle) ?? sides[0]).id)}
          >
            <JointGlyph color={row.color} pivot={row.pivot} />
            {partName(lang, row.part)}
          </button>
          {#each sides as h (h.id)}
            <button
              class="side"
              aria-pressed={viewer.handle === h.id}
              aria-label={partName(lang, h.part, h.side)}
              title={partName(lang, h.part, h.side)}
              onclick={() => toggle(h)}
            >
              {h.side === "r" ? "R" : "L"}
            </button>
          {/each}
        {/if}
      </li>
    {/each}
  </ul>
  <p class="hint">{t(lang, "pivotNote")}</p>

  <button class="section-head holds-head" aria-expanded={open.holds} onclick={() => (open.holds = !open.holds)}>
    <span class="twirl"><ChevronRight size={14} /></span>
    {t(lang, "holdsGroup")}
    {#if viewer.holds}<span class="count num">{viewer.holds.length}</span>{/if}
  </button>
  {#if open.holds}
    <JointHolds {viewer} />
  {/if}

  {#if fallback}
    <p class="hint">{t(lang, "copyFailed")}</p>
    <textarea class="code" readonly rows="8">{fallback}</textarea>
  {/if}
</div>
<!-- below the list and always in view, so the sliders are at hand whichever joint is picked -->
<section class="inspector" bind:this={inspector} onscroll={(e) => (scrolled = e.currentTarget.scrollTop > 0)}>
  {#if handle}
    <header class:over={scrolled}>
      <JointGlyph color={handleColor(handle.part)} pivot={isPivot(handle)} />
      <h2>{partName(lang, handle.part, handle.side)}</h2>
      <button
        class="icon-btn"
        aria-label={t(lang, "deselect")}
        title={t(lang, "deselect")}
        onclick={() => (viewer.handle = null)}
      >
        <X size={16} strokeWidth={1.75} />
      </button>
    </header>
    <button class="section-head" aria-expanded={open.rotations} onclick={() => (open.rotations = !open.rotations)}>
      <span class="twirl"><ChevronRight size={14} /></span>
      {t(lang, "rotations")}
    </button>
    {#if open.rotations}
      <JointSliders {viewer} {handle} />
    {/if}
    <div bind:this={position}>
      <button class="section-head" aria-expanded={open.position} onclick={() => (open.position = !open.position)}>
        <span class="twirl"><ChevronRight size={14} /></span>
        {t(lang, "position")}
      </button>
      {#if open.position}
        <JointPosition {viewer} {handle} />
      {/if}
    </div>
  {:else}
    <p class="hint"><strong>{t(lang, "noJoint")}</strong> {t(lang, "noJointHint")}</p>
  {/if}
</section>
<div class="tab-foot">
  <button class="btn" disabled={!viewer.edited} title={t(lang, "resetPoseHint")} onclick={() => viewer.resetPose()}>
    <RotateCcw size={15} strokeWidth={1.75} />{t(lang, "resetPose")}
  </button>
  <CopyButton
    {lang}
    label={t(lang, "copyAngles")}
    title={t(lang, "copyAnglesHint")}
    text={() => viewer.poseText()}
    ondone={(ok, text) => (fallback = ok ? "" : text)}
  />
</div>
