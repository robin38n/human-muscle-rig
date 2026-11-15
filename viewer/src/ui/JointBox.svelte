<script lang="ts">
  import { dofName, partName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const handle = $derived(viewer.handles.find((h) => h.id === viewer.handle));
  const rows = $derived(
    (handle?.box ?? []).map((ref) => {
      const j = viewer.rig.index.get(ref.joint)!;
      const [min, max] = viewer.rig.limit(j, ref.dof);
      return { ...ref, min, max, value: viewer.angles?.[ref.joint]?.[ref.dof] ?? 0 };
    }),
  );
</script>

{#if handle}
  <div class="joint-box" role="dialog" aria-label={partName(lang, handle.part, handle.side)}>
    <header>
      <strong>{partName(lang, handle.part, handle.side)}</strong>
      <button class="icon" aria-label={t(lang, "close")} onclick={() => (viewer.handle = null)}>✕</button>
    </header>
    {#each rows as row (`${row.joint}.${row.dof}`)}
      <label class="slider">
        <span class="label">{row.joint === "root" ? `${t(lang, "wholeFigure")}: ` : ""}{dofName(lang, row.dof)}</span>
        <span class="value">{Math.round(row.value)}°</span>
        <input
          type="range"
          min={row.min}
          max={row.max}
          step="1"
          value={row.value}
          oninput={(e) => viewer.setAngle(row.joint, row.dof, Number(e.currentTarget.value))}
          onchange={() => viewer.ground()}
        />
      </label>
    {/each}
    {#if handle.grip.length}
      {@const grip = viewer.grip(handle)}
      <label class="slider">
        <span class="label">{t(lang, "grip")}</span>
        <span class="value">{Math.round(grip * 100)} %</span>
        <input
          type="range"
          min="0"
          max="1"
          step="0.01"
          value={grip}
          oninput={(e) => viewer.setGrip(handle, Number(e.currentTarget.value))}
          onchange={() => viewer.ground()}
        />
      </label>
    {/if}
  </div>
{/if}
