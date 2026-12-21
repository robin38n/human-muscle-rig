<script lang="ts">
  import { BACKGROUNDS, FLOORS } from "../engine/backdrop";
  import { t } from "../i18n";
  import { BACKGROUND_TEXT, FLOOR_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";

  // What surrounds the figure: the floor and the background.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
</script>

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
      <button aria-pressed={viewer.scene.background === background} onclick={() => viewer.setScene({ background })}>
        {t(lang, BACKGROUND_TEXT[background])}
      </button>
    {/each}
  </div>
</div>
