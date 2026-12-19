<script lang="ts">
  import Activity from "@lucide/svelte/icons/activity";
  import Circle from "@lucide/svelte/icons/circle";
  import Columns2 from "@lucide/svelte/icons/columns-2";
  import Contrast from "@lucide/svelte/icons/contrast";
  import Crosshair from "@lucide/svelte/icons/crosshair";
  import Feather from "@lucide/svelte/icons/feather";
  import Focus from "@lucide/svelte/icons/focus";
  import Layers from "@lucide/svelte/icons/layers";
  import Mars from "@lucide/svelte/icons/mars";
  import MoveHorizontal from "@lucide/svelte/icons/move-horizontal";
  import PanelLeftClose from "@lucide/svelte/icons/panel-left-close";
  import PanelLeftOpen from "@lucide/svelte/icons/panel-left-open";
  import PersonStanding from "@lucide/svelte/icons/person-standing";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import Venus from "@lucide/svelte/icons/venus";
  import type { Mode } from "../engine/meta";
  import { layerName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { blocked } from "../state/layout";
  import RailMenu from "./RailMenu.svelte";
  import Range from "./Range.svelte";
  import { roving } from "./roving";
  import SceneMenu from "./SceneMenu.svelte";
  import { tip } from "./tip";
  import ViewMenu from "./ViewMenu.svelte";

  // The tools over the figure: a rail at the stage's left edge, one stop of Tab with the arrows along it (ui/roving.ts),
  // that folds into its first button (`open`, kept by Stage.svelte). Each item shows its state; the groups with
  // choices open a flyout beside it (ui/RailMenu.svelte). `width`: how wide the rail is, which the names of the models
  // in the comparison keep clear of.
  let {
    viewer,
    open,
    onfold,
    width = $bindable(0),
  }: { viewer: Viewer; open: boolean; onfold: () => void; width?: number } = $props();
  const MODES: Mode[] = ["normal", "xray", "isolate"];
  const MODE_ICONS = { normal: Circle, xray: Contrast, isolate: Focus }; // a disc, a half disc, a focus
  const lang = $derived(viewer.lang);
  // what the lighter model lacks: view modes and layers, in the comparison as well
  const lite = $derived(viewer.solidOnly);
  const why = $derived(t(lang, viewer.compare ? "notInCompare" : "notOnLite"));
  const MODELS = [
    { id: "full", icon: PersonStanding, label: "modelFull", note: "modelFullNote" },
    { id: "lite", icon: Feather, label: "modelLite", note: "modelLiteNote" },
    { id: "compare", icon: Columns2, label: "modelCompare", note: "modelCompareNote" },
  ] as const;
  const model = $derived(
    MODELS.find((m) => m.id === (viewer.compare ? "compare" : viewer.figure.variant)) ?? MODELS[0],
  );
  function choose(id: (typeof MODELS)[number]["id"]) {
    if (id === "compare") viewer.setCompare(true);
    else viewer.setVariant(id);
  }
  // the sex, where both bodies are built: one comparison at a time, of the models or of the sexes
  const SEXES = [
    { id: "male", icon: Mars, label: "sexMale", note: "sexMaleNote" },
    { id: "female", icon: Venus, label: "sexFemale", note: "sexFemaleNote" },
    { id: "compare", icon: Columns2, label: "sexCompare", note: "sexCompareNote" },
  ] as const;
  const sex = $derived(SEXES.find((s) => s.id === (viewer.compareBodies ? "compare" : viewer.figure.body)) ?? SEXES[0]);
  function chooseSex(id: (typeof SEXES)[number]["id"]) {
    if (id === "compare") void viewer.setCompareBodies(true);
    else viewer.setBody(id);
  }
  const ModeIcon = $derived(MODE_ICONS[viewer.mode]);
  const total = $derived(viewer.figure.meta.layers.length);
  const shown = $derived(viewer.figure.meta.layers.filter((l) => viewer.layers[l.id]).length);
  // how much longer than at rest counts as stretched, in the language's number format
  const percent = $derived(
    ((viewer.figure.stretch.threshold - 1) * 100).toLocaleString(lang === "de" ? "de-DE" : "en-GB", {
      maximumFractionDigits: 1,
    }),
  );

  // how far each item's label and flyout go to clear the rail, which is two columns on a short stage
  function edges(rail: HTMLElement) {
    const measure = () => {
      const right = rail.getBoundingClientRect().right;
      for (const item of rail.querySelectorAll<HTMLElement>(".rail-item"))
        item.style.setProperty("--edge", `${right - item.getBoundingClientRect().left}px`);
    };
    const sized = new ResizeObserver(measure);
    sized.observe(rail);
    return { destroy: () => sized.disconnect() };
  }

  // folded with focus in it (the window's choice back as full screen ends): focus goes to the fold button
  let fold: HTMLButtonElement | undefined = $state();
  let tools: HTMLElement | undefined = $state();
  $effect(() => {
    if (!open && tools?.contains(document.activeElement)) fold?.focus();
  });
</script>

<div class="rail float" bind:clientWidth={width} use:edges>
  <div class="rail-item">
    <button
      class="rail-button fold"
      bind:this={fold}
      aria-label={t(lang, "tools")}
      aria-expanded={open}
      aria-controls="rail-tools"
      onclick={onfold}
    >
      {#if open}
        <PanelLeftClose size={16} strokeWidth={1.75} />
      {:else}
        <PanelLeftOpen size={16} strokeWidth={1.75} />
      {/if}
    </button>
    <span class="rail-label" aria-hidden="true">{t(lang, "tools")}</span>
  </div>
  <div
    class="tools"
    id="rail-tools"
    role="toolbar"
    aria-orientation="vertical"
    aria-label={t(lang, "tools")}
    hidden={!open}
    bind:this={tools}
    use:roving
  >
    <!-- what is drawn: the view mode with its options, the model, the layers, the scene -->
    <RailMenu
      id="mode-menu"
      kind="mode"
      name={t(lang, "viewMode")}
      label="{t(lang, 'viewMode')}: {t(lang, viewer.mode)}"
    >
      {#snippet icon()}
        {@const solid = viewer.mode === "normal"}
        <ModeIcon size={solid ? 14 : 16} strokeWidth={1.75} fill={solid ? "currentColor" : "none"} />
      {/snippet}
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
        <p class="reason">{why}</p>
      {/if}
      {#if viewer.mode === "xray"}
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
    </RailMenu>
    {#if viewer.figure.hasLite}
      <RailMenu
        id="model-menu"
        kind="models"
        name={t(lang, "model")}
        label="{t(lang, 'model')}: {t(lang, model.label)}"
      >
        {#snippet icon()}
          <model.icon size={16} strokeWidth={1.75} />
        {/snippet}
        <div class="seg">
          {#each MODELS as m (m.id)}
            <button
              aria-pressed={model.id === m.id}
              disabled={m.id === "compare" && blocked(viewer.layout, "models")}
              onclick={() => choose(m.id)}
              use:tip={{ note: t(lang, m.note) }}
            >
              <m.icon size={15} strokeWidth={1.75} />
              {t(lang, m.label)}
            </button>
          {/each}
        </div>
        {#if blocked(viewer.layout, "models")}
          <p class="reason">{t(lang, "notWithSexes")}</p>
        {/if}
      </RailMenu>
    {/if}
    {#if viewer.bodies.length > 1}
      <RailMenu id="sex-menu" kind="sex" name={t(lang, "sex")} label="{t(lang, 'sex')}: {t(lang, sex.label)}">
        {#snippet icon()}
          <sex.icon size={16} strokeWidth={1.75} />
        {/snippet}
        <div class="seg">
          {#each SEXES as s (s.id)}
            <button
              aria-pressed={sex.id === s.id}
              disabled={s.id === "compare" && blocked(viewer.layout, "sexes")}
              onclick={() => chooseSex(s.id)}
              use:tip={{ note: t(lang, s.note) }}
            >
              <s.icon size={15} strokeWidth={1.75} />
              {t(lang, s.label)}
            </button>
          {/each}
        </div>
        {#if blocked(viewer.layout, "sexes")}
          <p class="reason">{t(lang, "notWithModels")}</p>
        {/if}
      </RailMenu>
    {/if}
    <RailMenu
      id="layers-menu"
      kind="layers"
      name={t(lang, "layers")}
      label={shown < total ? `${t(lang, "layers")}: ${t(lang, "layersShown", { shown, total })}` : t(lang, "layers")}
      reason={lite ? why : null}
      badge={shown < total ? `${shown}/${total}` : null}
    >
      {#snippet icon()}
        <Layers size={16} strokeWidth={1.75} />
      {/snippet}
      {#each viewer.figure.meta.layers as l (l.id)}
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
    </RailMenu>
    <SceneMenu {viewer} />
    <!-- how it is looked at -->
    <div class="rail-rule" role="separator"></div>
    <ViewMenu {viewer} />
    <div class="rail-item reset">
      <button
        class="rail-button"
        aria-label={t(lang, "withKey", { label: t(lang, "resetView"), key: "0" })}
        onclick={() => viewer.resetView()}
      >
        <RotateCcw size={16} strokeWidth={1.75} />
      </button>
      <span class="rail-label" aria-hidden="true">
        {t(lang, "withKey", { label: t(lang, "resetView"), key: "0" })}
      </span>
    </div>
    <!-- what the figure does: the muscles in use and the stretched ones, each in its colour (their legend is at the
           bottom right), and where its centre of mass lies -->
    <div class="rail-rule" role="separator"></div>
    <div class="rail-item use">
      <button
        class="rail-button"
        aria-label={t(lang, "inUse")}
        aria-describedby="use-note"
        aria-pressed={viewer.useShown}
        onclick={() => viewer.setUseShown(!viewer.useShown)}
      >
        <Activity size={16} strokeWidth={1.75} />
        <span class="swatch" aria-hidden="true"></span>
      </button>
      <span class="rail-label" aria-hidden="true">
        {t(lang, "inUse")}<small id="use-note">{t(lang, "inUseNote")}</small>
      </span>
    </div>
    <div class="rail-item stretch">
      <button
        class="rail-button"
        aria-label={t(lang, "stretched")}
        aria-describedby="stretch-note"
        aria-pressed={viewer.stretchShown}
        onclick={() => viewer.setStretchShown(!viewer.stretchShown)}
      >
        <MoveHorizontal size={16} strokeWidth={1.75} />
        <span class="swatch" aria-hidden="true"></span>
      </button>
      <span class="rail-label" aria-hidden="true">
        {t(lang, "stretched")}<small id="stretch-note">{t(lang, "stretchedNote", { percent })}</small>
      </span>
    </div>
    <div class="rail-item centre">
      <button
        class="rail-button"
        aria-label={t(lang, "centre")}
        aria-describedby="centre-note"
        aria-pressed={viewer.scene.centre === "on"}
        onclick={() => viewer.setScene({ centre: viewer.scene.centre === "on" ? "off" : "on" })}
      >
        <Crosshair size={16} strokeWidth={1.75} />
      </button>
      <span class="rail-label" aria-hidden="true">
        {t(lang, "centre")}<small id="centre-note">{t(lang, "centreNote")}</small>
      </span>
    </div>
  </div>
</div>
