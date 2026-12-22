<script lang="ts">
  import { type Handle, differs } from "../engine/solver";
  import { dofName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import SliderRow from "./SliderRow.svelte";

  // A slider per rotation of the joint within its limits, for what dragging cannot express. Its track fades where the
  // other rotations and the body leave no way (engine/limits.ts).
  let { viewer, handle }: { viewer: Viewer; handle: Handle } = $props();
  const lang = $derived(viewer.lang);
  const { rig, own } = $derived(viewer.figure);
  const angles = $derived(own.angles ?? {});
  const start = $derived(own.base?.angles ?? angles);
  const rows = $derived(
    handle.box.map((ref) => {
      const [min, max] = rig.limit(rig.index.get(ref.joint)!, ref.dof);
      const free = ref.joint === "root" ? undefined : own.room(ref.joint, ref.dof);
      return { ...ref, min, max, free, value: angles[ref.joint]?.[ref.dof] ?? 0 };
    }),
  );
  const fingers = $derived(handle.grip.map((joint) => ({ joint, dof: "flexion" })));
  const grip = $derived(handle.grip.length ? own.grip(handle) : 0);
  const degrees = (v: number) => `${Math.round(v)}°`.replace("-", "−");
</script>

{#each rows as row, i (`${row.joint}.${row.dof}`)}
  {#if row.joint === "root" && rows[i - 1]?.joint !== "root"}
    <h3 class="slider-group">{t(lang, "wholeFigure")}</h3>
  {/if}
  <SliderRow
    {lang}
    name={dofName(lang, row.dof)}
    text={degrees(row.value)}
    min={row.min}
    max={row.max}
    free={row.free}
    value={row.value}
    zero={Math.min(row.max, Math.max(row.min, 0))}
    changed={differs(angles, start, [row])}
    oninput={(v) => own.setAngle(row.joint, row.dof, v)}
    onchange={() => own.end()}
    onreset={() => own.resetAngles([row])}
  />
{/each}
{#if handle.grip.length}
  <SliderRow
    {lang}
    name={t(lang, "grip")}
    text="{Math.round(grip * 100)} %"
    min={0}
    max={1}
    step={0.01}
    value={grip}
    changed={differs(angles, start, fingers)}
    oninput={(v) => own.setGrip(handle, v)}
    onchange={() => own.end()}
    onreset={() => own.resetAngles(fingers)}
  />
{/if}
