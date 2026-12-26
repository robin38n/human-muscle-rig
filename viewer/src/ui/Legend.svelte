<script lang="ts">
  import { ROLES, atWorkRamp } from "../engine/roles";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  // how to read the colours of the switches In use and Stretched: each colour from none (light, or the grey of a muscle at
  // rest) to full (dark)
  let { viewer }: { viewer: Viewer } = $props();
  const ACTIVATION = ROLES.filter((role) => role !== "stretched");
  const lang = $derived(viewer.lang);
  const use = $derived(viewer.useShown ? viewer.figure.use : null);
  const roles = $derived(ACTIVATION.filter((role) => use?.[role]));
  const atWork = $derived(viewer.figure.atWork);
</script>

{#if viewer.useShown || viewer.stretchShown}
  <div class="legend float" role="group" aria-label={t(lang, "legend")}>
    {#if viewer.useShown && !roles.length}
      <p class="none">{t(lang, use ? "noWork" : "noUse")}</p>
    {/if}
    {#each roles as role (role)}
      <span class="ramp {role}" style:background={atWork ? atWorkRamp(role) : null} aria-hidden="true"></span>
      <span>{t(lang, role)}</span>
    {/each}
    {#if roles.length && atWork}
      <p class="ends">{t(lang, "atWork")}</p>
    {/if}
    {#if viewer.stretchShown}
      <span class="ramp stretched" aria-hidden="true"></span><span>{t(lang, "stretched")}</span>
    {/if}
    {#if viewer.stretchShown || (roles.length && !atWork)}
      <p class="ends">
        {t(lang, !viewer.stretchShown ? "lightDark" : roles.length && !atWork ? "lightDarkBoth" : "lightDarkFar")}
      </p>
    {/if}
  </div>
{/if}
