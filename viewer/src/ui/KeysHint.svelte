<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import X from "@lucide/svelte/icons/x";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { phone } from "./phone.svelte";
  import { help, hint, hintSeen } from "./shared.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  $effect(() => {
    if (phone.on && viewer.highlight.size) hintSeen();
  });
</script>

{#if !hint.seen && !navigator.webdriver}
  <div class="keys-hint float">
    <p>{t(lang, phone.on ? "touchHint" : "keysHint")}</p>
    {#if !phone.on}
      <button class="link" onclick={() => (help.open = true)}>{t(lang, "keysHintMore")}</button>
    {/if}
    <button
      class="icon-btn"
      aria-label={t(lang, "closeHint")}
      onclick={hintSeen}
      {@attach fromAction(tip, () => t(lang, "closeHint"))}
    >
      <X size={14} strokeWidth={1.75} />
    </button>
  </div>
{/if}
