<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Dialog from "./Dialog.svelte";
  import { help, hintSeen } from "./shared.svelte";
  import { keyRows, onMac } from "./stagekeys";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const sections = keyRows(onMac());
</script>

<Dialog {lang} of={help} kind="keys-help" onopen={hintSeen}>
  {#snippet title()}{t(lang, "keysHelp")}{/snippet}
  <div class="key-sections">
    {#each sections as section (section.title)}
      <section>
        <h3>{t(lang, section.title)}</h3>
        {#if section.note}<p class="hint">{t(lang, section.note)}</p>{/if}
        <dl>
          {#each section.rows as row (row.label)}
            <dt>
              {#if row.press}<kbd>{t(lang, row.press)}</kbd>{/if}
              {#each row.keys as key, i (i)}<kbd>{key === "Space" ? t(lang, "space") : key}</kbd>{/each}
            </dt>
            <dd>{t(lang, row.label)}</dd>
          {/each}
        </dl>
      </section>
    {/each}
  </div>
  <p class="hint">{t(lang, "helpTab")}</p>
</Dialog>
