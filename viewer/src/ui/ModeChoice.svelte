<script lang="ts">
  import type { Mode } from "../engine/meta";
  import { type Key, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Range from "./Range.svelte";
  import Seg from "./Seg.svelte";

  // The view mode: the three, why some are not offered, and the options of X-ray.
  let { viewer, selects = "clickSelects" }: { viewer: Viewer; selects?: Key } = $props();
  const MODES: Mode[] = ["normal", "xray", "isolate"];
  const lang = $derived(viewer.lang);
</script>

<Seg
  options={MODES.map((mode) => ({
    id: mode,
    text: t(lang, mode),
    note: mode === "isolate" ? t(lang, "isolateNote") : undefined,
    off: !viewer.modes.includes(mode),
  }))}
  value={viewer.mode}
  onchoose={(mode) => viewer.chooseMode(mode)}
/>
{#if viewer.modes.length < MODES.length}
  <p class="reason">{t(lang, viewer.compare ? "notInCompare" : "notOnLite")}</p>
{/if}
{#if viewer.mode === "xray"}
  <label class="slider">
    <span class="label">{t(lang, "opacity")}</span>
    <span class="value num">{Math.round(viewer.opacity * 100)} %</span>
    <Range min={0} max={1} step={0.01} value={viewer.opacity} oninput={(v) => viewer.setMode("xray", v)} />
  </label>
  <div class="pick">
    <span class="label" id="xray-pick">{t(lang, selects)}</span>
    <Seg
      labelledby="xray-pick"
      options={[
        { id: false, text: t(lang, "pickBones"), note: t(lang, "pickSolidNote") },
        { id: true, text: t(lang, "pickAll"), note: t(lang, "pickSoftNote") },
      ]}
      value={viewer.xrayPick}
      onchoose={(on) => viewer.setXrayPick(on)}
    />
  </div>
{/if}
