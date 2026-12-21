<script lang="ts">
  import { poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import type { Origin } from "../state/files";
  import MotionList from "./MotionList.svelte";
  import OpenFile from "./OpenFile.svelte";
  import { phone } from "./phone.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  let problem = $state(""); // why the last file chosen could not be opened
</script>

<!-- the arrow keys show the pose they move to (Viewer.pickPose); Enter, Space and a click show it too -->
<MotionList
  {viewer}
  kind="poses"
  shown={viewer.figure.clip ? null : viewer.figure.pose}
  {problem}
  onactivate={(key) => viewer.selectPose(key)}
  onfocus={(key) => viewer.pickPose(key)}
>
  {#snippet row(key: string)}
    {poseName(lang, key)}
    {#if viewer.placing === key}<span class="meta">{t(lang, "placing")}</span>{/if}
  {/snippet}
  {#snippet note(origin: Origin)}
    {#if origin.hung.length}
      <p class="hint list-note">
        {t(lang, "hangNote", { poses: origin.hung.map((key) => poseName(lang, key)).join(", ") })}
      </p>
    {/if}
  {/snippet}
</MotionList>
{#if !phone.on}
  <div class="tab-foot">
    <OpenFile {viewer} onproblem={(text) => (problem = text)} />
  </div>
{/if}
