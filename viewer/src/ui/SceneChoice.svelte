<script lang="ts">
  import { BACKGROUNDS, FLOORS } from "../engine/backdrop";
  import { t } from "../i18n";
  import { BACKGROUND_TEXT, FLOOR_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";
  import Seg from "./Seg.svelte";

  // What surrounds the figure: the floor and the background.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
</script>

<div class="setting">
  <span id="scene-floor">{t(lang, "floor")}</span>
  <Seg
    labelledby="scene-floor"
    options={FLOORS.map((floor) => ({ id: floor, text: t(lang, FLOOR_TEXT[floor]) }))}
    value={viewer.scene.floor}
    onchoose={(floor) => viewer.setScene({ floor })}
  />
</div>
<div class="setting">
  <span id="scene-background">{t(lang, "background")}</span>
  <Seg
    labelledby="scene-background"
    options={BACKGROUNDS.map((background) => ({ id: background, text: t(lang, BACKGROUND_TEXT[background]) }))}
    value={viewer.scene.background}
    onchoose={(background) => viewer.setScene({ background })}
  />
</div>
