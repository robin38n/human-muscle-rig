<script lang="ts">
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import Columns2 from "@lucide/svelte/icons/columns-2";
  import Feather from "@lucide/svelte/icons/feather";
  import Layers from "@lucide/svelte/icons/layers";
  import PersonStanding from "@lucide/svelte/icons/person-standing";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import type { Mode } from "../engine/meta";
  import { layerName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { inside } from "./inside";
  import Range from "./Range.svelte";
  import SceneMenu from "./SceneMenu.svelte";

  // `height`: how tall the bar is, which the model names in the comparison sit below
  let { viewer, height = $bindable(0) }: { viewer: Viewer; height?: number } = $props();
  const MODES: Mode[] = ["normal", "xray", "isolate"];
  const ACTIVATION = ["drives", "assists", "holds"] as const;
  const lang = $derived(viewer.lang);
  // what the lighter model lacks: view modes and layers, in the comparison as well
  const lite = $derived(viewer.solidOnly);
  const why = $derived(t(lang, viewer.compare ? "notInCompare" : "notOnLite"));
  const MODELS = [
    { id: "full", icon: PersonStanding, label: "modelFull", note: "modelFullNote" },
    { id: "lite", icon: Feather, label: "modelLite", note: "modelLiteNote" },
    { id: "compare", icon: Columns2, label: "modelCompare", note: "modelCompareNote" },
  ] as const;
  const model = $derived(viewer.compare ? "compare" : viewer.variant);
  function choose(id: (typeof MODELS)[number]["id"]) {
    if (id === "compare") viewer.setCompare(true);
    else viewer.setVariant(id);
  }
  const total = $derived(viewer.meta.layers.length);
  const shown = $derived(viewer.meta.layers.filter((l) => viewer.layers[l.id]).length);
  // how much longer than at rest counts as stretched, in the language's number format
  const percent = $derived(
    ((viewer.stretch.threshold - 1) * 100).toLocaleString(lang === "de" ? "de-DE" : "en-GB", {
      maximumFractionDigits: 1,
    }),
  );
  let open = $state(false);
  let menu: HTMLElement | undefined = $state();

  // the layers menu closes on a click outside it and on Escape
  function outside(e: MouseEvent) {
    if (open && !menu?.contains(e.target as Node)) open = false;
  }
  function key(e: KeyboardEvent) {
    if (e.key === "Escape") open = false;
  }
</script>

<svelte:window onpointerdown={outside} onkeydown={key} />

<div class="toolbar" bind:clientHeight={height}>
  <!-- the view mode, and under it what belongs to the chosen one -->
  <div class="mode">
    <div class="seg float" role="group" aria-label={t(lang, "viewMode")}>
      {#each MODES as mode (mode)}
        <button
          aria-pressed={viewer.mode === mode}
          disabled={!viewer.modes.includes(mode)}
          title={viewer.modes.includes(mode) ? undefined : why}
          onclick={() => viewer.setMode(mode)}
        >
          {t(lang, mode)}
        </button>
      {/each}
    </div>
    {#if viewer.mode === "xray"}
      <div class="xray float">
        <label class="slider">
          <span class="label">{t(lang, "opacity")}</span>
          <span class="value num">{Math.round(viewer.opacity * 100)} %</span>
          <Range min={0} max={1} step={0.01} value={viewer.opacity} oninput={(v) => viewer.setMode("xray", v)} />
        </label>
        <div class="pick">
          <span class="label" id="xray-pick">{t(lang, "clickSelects")}</span>
          <div class="seg" role="group" aria-labelledby="xray-pick">
            <button
              aria-pressed={!viewer.xrayPick}
              title={t(lang, "pickSolidNote")}
              onclick={() => viewer.setXrayPick(false)}
            >
              {t(lang, "pickBones")}
            </button>
            <button
              aria-pressed={viewer.xrayPick}
              title={t(lang, "pickSoftNote")}
              onclick={() => viewer.setXrayPick(true)}
            >
              {t(lang, "pickAll")}
            </button>
          </div>
        </div>
      </div>
    {:else if viewer.mode === "isolate" && !viewer.highlight.size}
      <p class="note float">{t(lang, "isolateEmpty")}</p>
    {/if}
  </div>
  {#if viewer.hasLite}
    <!-- the model drawn: names at a wide stage, icons at a narrow one -->
    <div class="seg float models" role="group" aria-label={t(lang, "model")}>
      {#each MODELS as m (m.id)}
        <button
          aria-pressed={model === m.id}
          aria-label={t(lang, m.label)}
          title={t(lang, m.note)}
          onclick={() => choose(m.id)}
        >
          <m.icon class="glyph" size={16} strokeWidth={1.75} />
          <span class="name">{t(lang, m.label)}</span>
        </button>
      {/each}
    </div>
  {/if}
  <div class="menu" bind:this={menu}>
    <button
      class="bar-button float"
      title={lite ? why : t(lang, "layers")}
      disabled={lite}
      aria-expanded={open && !lite}
      aria-haspopup="true"
      onclick={() => (open = !open)}
    >
      <Layers size={16} strokeWidth={1.75} />
      <span class="label">{t(lang, "layers")}</span>
      {#if shown < total && !lite}
        <span class="tally num">{shown}/{total}</span>
      {/if}
      <ChevronDown size={14} />
    </button>
    {#if open && !lite}
      <div class="popover float" role="group" aria-label={t(lang, "layers")} use:inside>
        {#each viewer.meta.layers as l (l.id)}
          <label class="option">
            <input
              class="check"
              type="checkbox"
              checked={viewer.layers[l.id]}
              onchange={(e) => viewer.setLayers({ [l.id]: e.currentTarget.checked })}
            />
            {layerName(lang, l.id)}
          </label>
        {/each}
      </div>
    {/if}
  </div>
  <SceneMenu {viewer} />
  <!-- what the figure does: the muscles in use and the stretched ones, and under them how to read their colours -->
  <div class="roles">
    <div class="switches">
      <label class="bar-button float use" title={t(lang, "inUseNote")}>
        <span class="swatch" aria-hidden="true"></span>
        <span class="label">{t(lang, "inUse")}</span>
        <input
          class="switch"
          type="checkbox"
          checked={viewer.useShown}
          onchange={(e) => viewer.setUseShown(e.currentTarget.checked)}
        />
      </label>
      <label class="bar-button float stretch" title={t(lang, "stretchedNote", { percent })}>
        <span class="swatch" aria-hidden="true"></span>
        <span class="label">{t(lang, "stretched")}</span>
        <input
          class="switch"
          type="checkbox"
          checked={viewer.stretchShown}
          onchange={(e) => viewer.setStretchShown(e.currentTarget.checked)}
        />
      </label>
    </div>
    {#if viewer.useShown || viewer.stretchShown}
      <div class="legend float" role="group" aria-label={t(lang, "legend")}>
        {#if viewer.useShown && !viewer.use}
          <p class="none">{t(lang, "noUse")}</p>
        {:else if viewer.useShown}
          {#each ACTIVATION.filter((r) => viewer.use?.[r]) as role (role)}
            <span class="ramp {role}" aria-hidden="true"></span><span>{t(lang, role)}</span>
          {/each}
        {/if}
        {#if viewer.stretchShown}
          <span class="ramp stretched" aria-hidden="true"></span><span>{t(lang, "stretched")}</span>
        {/if}
        {#if (viewer.useShown && viewer.use) || viewer.stretchShown}
          <p class="ends">
            {t(
              lang,
              !viewer.stretchShown ? "lightDark" : viewer.useShown && viewer.use ? "lightDarkBoth" : "lightDarkFar",
            )}
          </p>
        {/if}
      </div>
    {/if}
  </div>
  <button class="bar-button float reset" title={t(lang, "resetView")} onclick={() => viewer.resetView()}>
    <RotateCcw size={16} strokeWidth={1.75} />
    <span class="label">{t(lang, "resetView")}</span>
  </button>
</div>
