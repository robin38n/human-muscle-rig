<script lang="ts">
  import type { Viewer } from "./state.svelte";
  import Panel from "./ui/Panel.svelte";

  let { viewer }: { viewer: Viewer } = $props();
</script>

<Panel {viewer} hidden={!viewer.uiVisible} />
<footer id="footer" hidden={!viewer.uiVisible}>{viewer.meta.attribution}</footer>
