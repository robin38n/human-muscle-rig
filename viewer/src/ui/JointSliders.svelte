<script lang="ts">
  import type { Handle } from "../engine/solver";
  import { dofName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Range from "./Range.svelte";

  // A slider per rotation of the joint within its limits, for what dragging cannot express.
  let { viewer, handle }: { viewer: Viewer; handle: Handle } = $props();
  const lang = $derived(viewer.lang);
  const rows = $derived(
    handle.box.map((ref) => {
      const [min, max] = viewer.rig.limit(viewer.rig.index.get(ref.joint)!, ref.dof);
      return { ...ref, min, max, value: viewer.angles?.[ref.joint]?.[ref.dof] ?? 0 };
    }),
  );
  const grip = $derived(handle.grip.length ? viewer.grip(handle) : 0);
  const degrees = (v: number) => `${Math.round(v)}°`.replace("-", "−");
</script>

{#each rows as row, i (`${row.joint}.${row.dof}`)}
  {#if row.joint === "root" && rows[i - 1]?.joint !== "root"}
    <h3 class="slider-group">{t(lang, "wholeFigure")}</h3>
  {/if}
  <label class="slider">
    <span class="label">{dofName(lang, row.dof)}</span>
    <span class="value num">{degrees(row.value)}</span>
    <Range
      min={row.min}
      max={row.max}
      value={row.value}
      zero={Math.min(row.max, Math.max(row.min, 0))}
      oninput={(v) => viewer.setAngle(row.joint, row.dof, v)}
      onchange={() => viewer.ground()}
    />
  </label>
{/each}
{#if handle.grip.length}
  <label class="slider">
    <span class="label">{t(lang, "grip")}</span>
    <span class="value num">{Math.round(grip * 100)} %</span>
    <Range
      min={0}
      max={1}
      step={0.01}
      value={grip}
      oninput={(v) => viewer.setGrip(handle, v)}
      onchange={() => viewer.ground()}
    />
  </label>
{/if}
