<script lang="ts">
  import { AXES, type Axis, type Place, placeOf, placeRange } from "../engine/position";
  import type { Handle } from "../engine/solver";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { AXIS_LABEL, cmRange, moved, placeText, toCm } from "./joints";
  import SliderRow from "./SliderRow.svelte";

  // Where the joint's handle is. A slider asks the drag solver to bring it elsewhere and shows how far it got;
  // not while the figure keeps its holds, where moving one joint moves the whole figure.
  let { viewer, handle }: { viewer: Viewer; handle: Handle } = $props();
  const lang = $derived(viewer.lang);
  const world = $derived(viewer.rig.world(viewer.rig.solve(viewer.angles ?? {}), viewer.rootTranslation));
  const now = $derived(placeOf(viewer.rig, world, handle));
  const ranges = $derived(viewer.holds ? null : placeRange(viewer.rig, world, handle));
  const start = $derived.by(() => {
    if (!viewer.base) return now;
    const { angles, rootTranslation } = viewer.base;
    return placeOf(viewer.rig, viewer.rig.world(viewer.rig.solve(angles), rootTranslation), handle);
  });

  // While one slider is held, the other two axes keep aiming at where they were when it was taken: what
  // gave way to the slider comes back when the slider does.
  let held: { from: Place; reached: Place } | null = null;
  const same = (a: Place, b: Place) => AXES.every((axis) => a[axis] === b[axis]);

  function move(axis: Axis, cm: number) {
    const from = held && same(held.reached, now) ? held.from : now;
    viewer.moveHandle(handle, from, axis, cm / 100);
    held = { from, reached: now };
  }
  // Letting go sets the figure down. A slider only reports it when its value has changed, and one pushed
  // against a limit has not, so the pointer is watched as well.
  function release() {
    if (!held) return;
    held = null;
    viewer.ground();
  }
  function reset(axis: Axis) {
    held = null;
    viewer.resetPlace(handle, axis);
  }
</script>

<svelte:window onpointerup={release} onpointercancel={release} />

{#each AXES as axis (axis)}
  {@const name = t(lang, AXIS_LABEL[axis])}
  {#if ranges}
    {@const [min, max] = cmRange(ranges[axis])}
    <SliderRow
      {lang}
      {name}
      text={placeText(lang, axis, now[axis])}
      {min}
      {max}
      value={toCm(now[axis])}
      zero={Math.min(max, Math.max(min, 0))}
      changed={moved(now[axis], start[axis])}
      oninput={(cm) => move(axis, cm)}
      onchange={release}
      onreset={() => reset(axis)}
    />
  {:else}
    <div class="slider">
      <span class="label">{name}</span>
      <span class="value num">{placeText(lang, axis, now[axis])}</span>
    </div>
  {/if}
{/each}
{#if !ranges}
  <p class="hint">{t(lang, viewer.holds ? "positionHeld" : "positionFixed")}</p>
{/if}
