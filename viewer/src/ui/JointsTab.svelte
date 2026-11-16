<script lang="ts">
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import X from "@lucide/svelte/icons/x";
  import type { Handle } from "../engine/solver";
  import { partName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import CopyButton from "./CopyButton.svelte";
  import JointGlyph from "./JointGlyph.svelte";
  import JointSliders from "./JointSliders.svelte";
  import { handleColor, isPivot, jointRows } from "./joints";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const rows = $derived(jointRows(viewer.handles));
  const handle = $derived(viewer.handles.find((h) => h.id === viewer.handle));
  let fallback = $state("");

  const toggle = (h: Handle) => (viewer.handle = viewer.handle === h.id ? null : h.id);
</script>

<div class="scroll fit">
  <p class="hint">{t(lang, "editHint")}</p>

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
              onclick={() => toggle(h)}>{h.side === "r" ? "R" : "L"}</button
            >
          {/each}
        {/if}
      </li>
    {/each}
  </ul>
  <p class="hint">{t(lang, "pivotNote")}</p>

  {#if fallback}
    <p class="hint">{t(lang, "copyFailed")}</p>
    <textarea class="code" readonly rows="8">{fallback}</textarea>
  {/if}
</div>
<!-- below the list and always in view, so the sliders are at hand whichever joint is picked -->
<section class="inspector">
  {#if handle}
    <header>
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
    <JointSliders {viewer} {handle} />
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
