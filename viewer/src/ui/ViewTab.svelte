<script lang="ts">
  import { percent, t } from "../i18n";
  import { THEME_CHOICES, THEME_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";
  import LangChoice from "./LangChoice.svelte";
  import LayersChoice from "./LayersChoice.svelte";
  import ModeChoice from "./ModeChoice.svelte";
  import ModelChoice from "./ModelChoice.svelte";
  import SceneChoice from "./SceneChoice.svelte";
  import SexChoice from "./SexChoice.svelte";
  import { about } from "./shared.svelte";
  import ViewSteps from "./ViewSteps.svelte";

  // A phone's tools, in words: what the rail over the figure and the panel's head hold on a larger screen.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const over = $derived(percent(lang, viewer.figure.stretch.threshold - 1));
</script>

{#snippet row(name: string, note: string, on: boolean, set: (on: boolean) => void)}
  <label class="switch-row">
    <span>{name}<small>{note}</small></span>
    <input class="switch" type="checkbox" checked={on} onchange={(e) => set(e.currentTarget.checked)} />
  </label>
{/snippet}

<div class="scroll view-tab">
  <section class="mode"><ModeChoice {viewer} /></section>
  <section>
    {@render row(t(lang, "inUse"), t(lang, "inUseNote"), viewer.useShown, (on) => viewer.setUseShown(on))}
    {@render row(t(lang, "stretched"), t(lang, "stretchedNote", { percent: over }), viewer.stretchShown, (on) =>
      viewer.setStretchShown(on),
    )}
    {@render row(t(lang, "centre"), t(lang, "centreNote"), viewer.scene.centre === "on", (on) =>
      viewer.setScene({ centre: on ? "on" : "off" }),
    )}
  </section>
  <section>
    {#if viewer.figure.hasLite}
      <div class="setting models-row">
        <span>{t(lang, "model")}</span>
        <ModelChoice {viewer} />
      </div>
    {/if}
    {#if viewer.bodies.length > 1}
      <div class="setting models-row">
        <span>{t(lang, "sex")}</span>
        <SexChoice {viewer} />
      </div>
    {/if}
  </section>
  <section>
    <h2>{t(lang, "layers")}</h2>
    <LayersChoice {viewer} />
    {#if viewer.solidOnly}<p class="hint">{t(lang, "notOnLite")}</p>{/if}
  </section>
  <section>
    <SceneChoice {viewer} />
    <div class="setting">
      <span id="view-theme">{t(lang, "theme")}</span>
      <div class="seg" role="group" aria-labelledby="view-theme">
        {#each THEME_CHOICES as choice (choice)}
          <button aria-pressed={viewer.theme === choice} onclick={() => viewer.setTheme(choice)}>
            {t(lang, THEME_TEXT[choice])}
          </button>
        {/each}
      </div>
    </div>
    <div class="setting">
      <span>{t(lang, "language")}</span>
      <LangChoice {viewer} />
    </div>
  </section>
  <section><ViewSteps {viewer} /></section>
  <button class="link" aria-haspopup="dialog" onclick={() => (about.open = true)}>{t(lang, "creditShort")}</button>
</div>
