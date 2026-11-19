<script lang="ts">
  import Box from "@lucide/svelte/icons/box";
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import { BACKGROUNDS, FLOORS } from "../engine/backdrop";
  import { t } from "../i18n";
  import { BACKGROUND_TEXT, FLOOR_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";

  // The model drawn, and what surrounds it: the floor and the background. Built like the layers menu beside it.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const MODELS = ["full", "lite"] as const;
  let open = $state(false);
  let menu: HTMLElement | undefined = $state();

  function outside(e: MouseEvent) {
    if (open && !menu?.contains(e.target as Node)) open = false;
  }
  function key(e: KeyboardEvent) {
    if (e.key === "Escape") open = false;
  }
</script>

<svelte:window onpointerdown={outside} onkeydown={key} />

<div class="menu scene" bind:this={menu}>
  <button
    class="bar-button float"
    title={t(lang, "scene")}
    aria-expanded={open}
    aria-haspopup="true"
    onclick={() => (open = !open)}
  >
    <Box size={16} strokeWidth={1.75} />
    <span class="label">{t(lang, "scene")}</span>
    {#if viewer.variant === "lite"}
      <span class="tally">{t(lang, "modelLite")}</span>
    {/if}
    <ChevronDown size={14} />
  </button>
  {#if open}
    <div class="popover float" role="group" aria-label={t(lang, "scene")}>
      {#if viewer.hasLite}
        <div class="setting">
          <span id="scene-model">{t(lang, "model")}</span>
          <div class="seg" role="group" aria-labelledby="scene-model">
            {#each MODELS as variant (variant)}
              <button
                aria-pressed={viewer.variant === variant}
                title={t(lang, variant === "lite" ? "modelLiteNote" : "modelFullNote")}
                onclick={() => viewer.setVariant(variant)}
              >
                {t(lang, variant === "lite" ? "modelLite" : "modelFull")}
              </button>
            {/each}
          </div>
        </div>
      {/if}
      <div class="setting">
        <span id="scene-floor">{t(lang, "floor")}</span>
        <div class="seg" role="group" aria-labelledby="scene-floor">
          {#each FLOORS as floor (floor)}
            <button aria-pressed={viewer.scene.floor === floor} onclick={() => viewer.setScene({ floor })}>
              {t(lang, FLOOR_TEXT[floor])}
            </button>
          {/each}
        </div>
      </div>
      <div class="setting">
        <span id="scene-background">{t(lang, "background")}</span>
        <div class="seg" role="group" aria-labelledby="scene-background">
          {#each BACKGROUNDS as background (background)}
            <button
              aria-pressed={viewer.scene.background === background}
              onclick={() => viewer.setScene({ background })}
            >
              {t(lang, BACKGROUND_TEXT[background])}
            </button>
          {/each}
        </div>
      </div>
    </div>
  {/if}
</div>
