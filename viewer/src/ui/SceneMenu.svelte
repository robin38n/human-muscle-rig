<script lang="ts">
  import Box from "@lucide/svelte/icons/box";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import RailMenu from "./RailMenu.svelte";
  import SceneChoice from "./SceneChoice.svelte";

  // An item of the rail like the layers above it.
  let { viewer }: { viewer: Viewer } = $props();
</script>

<RailMenu id="scene-menu" kind="scene" name={t(viewer.lang, "scene")}>
  {#snippet icon()}
    <Box size={16} strokeWidth={1.75} />
  {/snippet}
  <SceneChoice {viewer} />
</RailMenu>
