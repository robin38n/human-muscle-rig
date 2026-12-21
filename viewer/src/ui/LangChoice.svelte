<script lang="ts">
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const LANGS: Lang[] = ["en", "de"];
</script>

<div class="seg" role="group" aria-label={t(viewer.lang, "language")}>
  {#each LANGS as code (code)}
    <button aria-pressed={viewer.lang === code} lang={code} onclick={() => viewer.setLang(code)}>
      {code.toUpperCase()}
    </button>
  {/each}
</div>
