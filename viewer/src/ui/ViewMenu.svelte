<script lang="ts">
  import Rotate3d from "@lucide/svelte/icons/rotate-3d";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import RailMenu from "./RailMenu.svelte";
  import ViewSteps from "./ViewSteps.svelte";

  // An item of the rail like Layers and Scene, a disclosure, not a menu: it holds a setting too.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
</script>

<RailMenu id="view-menu" kind="view-menu" name={t(lang, "viewMenu")} note={t(lang, "viewMenuNote")}>
  {#snippet icon()}
    <Rotate3d size={16} strokeWidth={1.75} />
  {/snippet}
  <ViewSteps {viewer} />
</RailMenu>
