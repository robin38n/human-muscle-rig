<script lang="ts">
  import { AXES, type Axis, type Place, placeOf, placeRange } from "../engine/position";
  import type { Handle } from "../engine/solver";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { AXIS_LABEL, cmRange, moved, placeText, toCm } from "./joints";
  import SliderRow from "./SliderRow.svelte";

  let { viewer, handle }: { viewer: Viewer; handle: Handle } = $props();
  const lang = $derived(viewer.lang);
  const { rig, own } = $derived(viewer.figure);
  const world = $derived(rig.world(rig.solve(own.angles ?? {}), own.rootTranslation));
  const now = $derived(placeOf(rig, world, handle));
  const ranges = $derived(own.holds ? null : placeRange(rig, world, handle));
  const start = $derived.by(() => {
    if (!own.base) return now;
    const { angles, rootTranslation } = own.base;
    return placeOf(rig, rig.world(rig.solve(angles), rootTranslation), handle);
  });

  let held: { from: Place; reached: Place } | null = null;
  const same = (a: Place, b: Place) => AXES.every((axis) => a[axis] === b[axis]);

  function move(axis: Axis, cm: number) {
    const from = held && same(held.reached, now) ? held.from : now;
    own.moveHandle(handle, from, axis, cm / 100);
    held = { from, reached: now };
  }
  function release() {
    if (!held) return;
    held = null;
    own.end();
  }
  function reset(axis: Axis) {
    held = null;
    own.resetPlace(handle, axis);
  }
</script>

<svelte:window onpointerup={release} onpointercancel={release} />

{#each AXES as axis (axis)}
  {const name = $derived(t(lang, AXIS_LABEL[axis]))}
  {#if ranges}
    {const [min, max] = $derived(cmRange(ranges[axis]))}
    <SliderRow
      {lang}
      {name}
      text={placeText(lang, axis, now[axis])}
      {min}
      {max}
      value={toCm(now[axis])}
      zero={0}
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
  <p class="hint">{t(lang, own.holds ? "positionHeld" : "positionFixed")}</p>
{/if}
