<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  // how to read the colours of the switches In use and Stretched: each colour from none (light) to full (dark)
  let { viewer }: { viewer: Viewer } = $props();
  const ACTIVATION = ["drives", "assists", "holds"] as const;
  const lang = $derived(viewer.lang);
</script>

{#if viewer.useShown || viewer.stretchShown}
  <div class="legend float" role="group" aria-label={t(lang, "legend")}>
    {#if viewer.useShown && !viewer.figure.use}
      <p class="none">{t(lang, "noUse")}</p>
    {:else if viewer.useShown}
      {#each ACTIVATION.filter((r) => viewer.figure.use?.[r]) as role (role)}
        <span class="ramp {role}" aria-hidden="true"></span><span>{t(lang, role)}</span>
      {/each}
    {/if}
    {#if viewer.stretchShown}
      <span class="ramp stretched" aria-hidden="true"></span><span>{t(lang, "stretched")}</span>
    {/if}
    {#if (viewer.useShown && viewer.figure.use) || viewer.stretchShown}
      <p class="ends">
        {t(
          lang,
          !viewer.stretchShown ? "lightDark" : viewer.useShown && viewer.figure.use ? "lightDarkBoth" : "lightDarkFar",
        )}
      </p>
    {/if}
  </div>
{/if}
