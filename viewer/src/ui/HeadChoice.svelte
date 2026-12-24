<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Seg from "./Seg.svelte";

  // The full model's head with its face, with or without hair, or the plain one; the lighter model's is always plain.
  let { viewer, id }: { viewer: Viewer; id: string } = $props();
  const lang = $derived(viewer.lang);
  const lite = $derived(viewer.figure.variant === "lite");
</script>

{#if viewer.figure.meta.plainHead}
  <div class="setting">
    <span {id}>{t(lang, "head")}</span>
    <Seg
      labelledby={id}
      options={[
        { id: "face" as const, text: t(lang, "headFace"), note: t(lang, "headFaceNote"), off: lite },
        { id: "shaved" as const, text: t(lang, "headShaved"), note: t(lang, "headShavedNote"), off: lite },
        { id: "plain" as const, text: t(lang, "headPlain"), note: t(lang, "headPlainNote"), off: lite },
      ]}
      value={lite ? "plain" : viewer.figure.head}
      onchoose={(head) => viewer.setHead(head)}
    />
  </div>
{/if}
