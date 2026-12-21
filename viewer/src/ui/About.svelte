<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import Dialog from "./Dialog.svelte";
  import { about } from "./shared.svelte";

  // The model's credit and licence in full, as the metadata words it (docs/INTEGRATION.md "Attribution"), opened by
  // the credit at the panel's foot.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const meta = $derived(viewer.figure.meta);
  // the credit's addresses as links
  const parts = $derived(
    meta.attribution.split(/(https?:\/\/[^\s)]+)/).map((text, i) => ({ text, url: i % 2 === 1 ? text : null })),
  );
  const notice = $derived(meta.files.notice ? `./model/${meta.files.notice}` : null); // where viewer-assets copies it
  const SOURCE = "https://github.com/robin38n/human-muscle-rig";
  const away = { target: "_blank", rel: "noreferrer" }; // links open beside the viewer
</script>

<Dialog {lang} of={about} kind="about">
  {#snippet title()}{meta.name} <span class="version">{meta.version}</span>{/snippet}
  <div class="about-body">
    <h3>{t(lang, "aboutCredit")}</h3>
    <p lang="en">
      {#each parts as part, i (i)}{#if part.url}<a href={part.url} {...away}>
            {part.text}
          </a>{:else}{part.text}{/if}{/each}
    </p>
    {#if notice}
      <p><a href={notice} {...away}>{t(lang, "aboutNotice")}</a></p>
    {/if}
    <p><a href={SOURCE} {...away}>{t(lang, "aboutSource")}</a></p>
    <p class="hint">{t(lang, "aboutSoftware")}</p>
  </div>
</Dialog>
