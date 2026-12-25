<script lang="ts">
  import { t } from "../i18n";
  import { THEME_CHOICES, THEME_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";
  import HeadChoice from "./HeadChoice.svelte";
  import LangChoice from "./LangChoice.svelte";
  import LayersChoice from "./LayersChoice.svelte";
  import ModeChoice from "./ModeChoice.svelte";
  import ModelChoice from "./ModelChoice.svelte";
  import SceneChoice from "./SceneChoice.svelte";
  import Seg from "./Seg.svelte";
  import SexChoice from "./SexChoice.svelte";
  import { about } from "./shared.svelte";
  import { SHOWS } from "./shows";
  import ViewSides from "./ViewSides.svelte";
  import ViewSteps from "./ViewSteps.svelte";

  // A phone's tools, in words: what the rail over the figure and the panel's head hold on a larger screen.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
</script>

<div class="scroll view-tab">
  <section class="mode"><ModeChoice {viewer} selects="tapSelects" /></section>
  <section><ViewSides {viewer} /></section>
  <section>
    {#each SHOWS as show (show.id)}
      <label class="switch-row">
        <span>{t(lang, show.label)}<small>{show.note(viewer)}</small></span>
        <input
          class="switch"
          type="checkbox"
          checked={show.on(viewer)}
          onchange={(e) => show.set(viewer, e.currentTarget.checked)}
        />
      </label>
    {/each}
  </section>
  <section>
    {#if viewer.figure.hasLite}
      <div class="setting models-row">
        <span id="view-model">{t(lang, "model")}</span>
        <ModelChoice {viewer} labelledby="view-model" compare={false} />
      </div>
    {/if}
    {#if viewer.bodies.length > 1}
      <div class="setting models-row">
        <span id="view-sex">{t(lang, "sex")}</span>
        <SexChoice {viewer} labelledby="view-sex" compare={false} />
      </div>
    {/if}
  </section>
  <section>
    <h2>{t(lang, "layers")}</h2>
    <LayersChoice {viewer} />
    <HeadChoice {viewer} id="view-head" />
    {#if viewer.solidOnly}<p class="hint">{t(lang, "notOnLite")}</p>{/if}
  </section>
  <section>
    <SceneChoice {viewer} />
    <div class="setting">
      <span id="view-theme">{t(lang, "theme")}</span>
      <Seg
        labelledby="view-theme"
        options={THEME_CHOICES.map((choice) => ({ id: choice, text: t(lang, THEME_TEXT[choice]) }))}
        value={viewer.theme}
        onchoose={(choice) => viewer.setTheme(choice)}
      />
    </div>
    <div class="setting">
      <span>{t(lang, "language")}</span>
      <LangChoice {viewer} />
    </div>
  </section>
  <section><ViewSteps {viewer} /></section>
  <section><p class="hint">{t(lang, "touchHint")}</p></section>
  <button class="link" aria-haspopup="dialog" onclick={() => (about.open = true)}>{t(lang, "creditShort")}</button>
</div>
