<script lang="ts">
  import type { Mode } from "../engine/meta";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";
  import Range from "./Range.svelte";
  import { tip } from "./tip";

  // The view mode: the three, why some are not offered, and the options of X-ray.
  let { viewer }: { viewer: Viewer } = $props();
  const MODES: Mode[] = ["normal", "xray", "isolate"];
  const lang = $derived(viewer.lang);
</script>

<div class="seg">
  {#each MODES as mode (mode)}
    <button
      aria-pressed={viewer.mode === mode}
      disabled={!viewer.modes.includes(mode)}
      onclick={() => viewer.setMode(mode)}
    >
      {t(lang, mode)}
    </button>
  {/each}
</div>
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
    <span class="label" id="xray-pick">{t(lang, phone.on ? "tapSelects" : "clickSelects")}</span>
    <div class="seg" role="group" aria-labelledby="xray-pick">
      <button
        aria-pressed={!viewer.xrayPick}
        onclick={() => viewer.setXrayPick(false)}
        use:tip={{ note: t(lang, "pickSolidNote") }}
      >
        {t(lang, "pickBones")}
      </button>
      <button
        aria-pressed={viewer.xrayPick}
        onclick={() => viewer.setXrayPick(true)}
        use:tip={{ note: t(lang, "pickSoftNote") }}
      >
        {t(lang, "pickAll")}
      </button>
    </div>
  </div>
{/if}
