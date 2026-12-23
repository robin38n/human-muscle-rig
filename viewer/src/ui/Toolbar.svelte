<script lang="ts">
  import Circle from "@lucide/svelte/icons/circle";
  import Contrast from "@lucide/svelte/icons/contrast";
  import Focus from "@lucide/svelte/icons/focus";
  import Layers from "@lucide/svelte/icons/layers";
  import PanelLeftClose from "@lucide/svelte/icons/panel-left-close";
  import PanelLeftOpen from "@lucide/svelte/icons/panel-left-open";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import HeadChoice from "./HeadChoice.svelte";
  import LayersChoice from "./LayersChoice.svelte";
  import ModeChoice from "./ModeChoice.svelte";
  import ModelChoice, { modelShown } from "./ModelChoice.svelte";
  import RailMenu from "./RailMenu.svelte";
  import { roving } from "./roving";
  import SceneMenu from "./SceneMenu.svelte";
  import SexChoice, { sexShown } from "./SexChoice.svelte";
  import { SHOWS } from "./shows";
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
  const MODE_ICONS = { normal: Circle, xray: Contrast, isolate: Focus }; // a disc, a half disc, a focus
  const lang = $derived(viewer.lang);
  // what the lighter model lacks: view modes and layers, in the comparison as well
  const lite = $derived(viewer.solidOnly);
  const why = $derived(t(lang, viewer.compare ? "notInCompare" : "notOnLite"));
  const model = $derived(modelShown(viewer));
  const sex = $derived(sexShown(viewer));
  const ModeIcon = $derived(MODE_ICONS[viewer.mode]);
  const total = $derived(viewer.figure.meta.layers.length);
  const shown = $derived(viewer.figure.meta.layers.filter((l) => viewer.layers[l.id]).length);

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
      <ModeChoice {viewer} />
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
        <ModelChoice {viewer} />
      </RailMenu>
    {/if}
    {#if viewer.bodies.length > 1}
      <RailMenu
        id="sex-menu"
        kind="sex"
        name={t(lang, "sex")}
        label="{t(lang, 'sex')}: {t(lang, sex.label)}"
        onopen={() => viewer.expectOther()}
      >
        {#snippet icon()}
          <sex.icon size={16} strokeWidth={1.75} />
        {/snippet}
        <SexChoice {viewer} />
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
      <LayersChoice {viewer} />
      <HeadChoice {viewer} id="layers-head" />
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
    <!-- what the figure does: to which side, the muscles in use and the stretched ones, each in its colour (their
           legend is at the bottom right), and where its centre of mass lies -->
    <div class="rail-rule" role="separator"></div>
    {#each SHOWS as show (show.id)}
      {@const label = t(lang, show.label)}
      {@const name = show.key ? t(lang, "withKey", { label, key: show.key }) : label}
      {@const off = show.off?.(viewer) ?? null}
      <div class="rail-item {show.id}">
        <button
          class="rail-button"
          aria-label={name}
          aria-describedby="{show.id}-note"
          aria-pressed={show.on(viewer)}
          aria-disabled={off !== null || undefined}
          onclick={() => off === null && show.set(viewer, !show.on(viewer))}
        >
          <show.icon size={16} strokeWidth={1.75} />
          {#if show.colour}
            <span class="swatch" aria-hidden="true"></span>
          {/if}
        </button>
        <span class="rail-label" aria-hidden="true">
          {name}<small id="{show.id}-note">{off ?? show.note(viewer)}</small>
        </span>
      </div>
    {/each}
  </div>
</div>
