<script lang="ts">
  import type { Lang, Mode } from "../engine/meta";
  import { layerName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const MODES: Mode[] = ["normal", "xray", "isolate"];
  const LANGS: Lang[] = ["en", "de"];
  const lang = $derived(viewer.lang);
  let menu: HTMLDetailsElement | undefined = $state();

  // the layers menu closes on any click outside it
  function outside(e: MouseEvent) {
    if (menu?.open && !menu.contains(e.target as Node)) menu.open = false;
  }
</script>

<svelte:window onclick={outside} />

<div class="toolbar">
  <div class="segmented" role="group" aria-label="Mode">
    {#each MODES as mode (mode)}
      <button class:on={viewer.mode === mode} aria-pressed={viewer.mode === mode} onclick={() => viewer.setMode(mode)}>
        {t(lang, mode)}
      </button>
    {/each}
  </div>
  {#if viewer.mode === "xray"}
    <label class="inline">
      {t(lang, "opacity")}
      <input
        type="range"
        min="0.05"
        max="1"
        step="0.01"
        value={viewer.opacity}
        oninput={(e) => viewer.setMode("xray", Number(e.currentTarget.value))}
      />
    </label>
  {/if}
  <details class="menu" bind:this={menu}>
    <summary>{t(lang, "layers")}</summary>
    <div class="menu-body">
      {#each viewer.meta.layers as l (l.id)}
        <label>
          <input
            type="checkbox"
            checked={viewer.layers[l.id]}
            onchange={(e) => viewer.setLayers({ [l.id]: e.currentTarget.checked })}
          />
          {layerName(lang, l.id)}
        </label>
      {/each}
    </div>
  </details>
  <div class="segmented" role="group" aria-label="Language">
    {#each LANGS as code (code)}
      <button class:on={lang === code} aria-pressed={lang === code} onclick={() => (viewer.lang = code)}>{code}</button>
    {/each}
  </div>
</div>
