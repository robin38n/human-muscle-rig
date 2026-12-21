<script lang="ts">
  import X from "@lucide/svelte/icons/x";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { about } from "./shared.svelte";
  import { tip } from "./tip";

  // The model's credit and licence in full, as the metadata words it (docs/INTEGRATION.md "Attribution"), opened by
  // the credit at the panel's foot: a modal dialog like the keyboard help, which gives focus back where it was.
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
  let dialog: HTMLDialogElement | undefined = $state();
  let from: Element | null = null;

  $effect(() => {
    if (!dialog) return;
    if (about.open && !dialog.open) {
      from = document.activeElement;
      dialog.showModal();
    } else if (!about.open && dialog.open) dialog.close();
  });

  function closed() {
    about.open = false;
    if (from instanceof HTMLElement && from.isConnected) from.focus();
    from = null;
  }
</script>

<dialog class="about" bind:this={dialog} aria-labelledby="about-title" onclose={closed}>
  <header>
    <h2 id="about-title">{meta.name} <span class="version">{meta.version}</span></h2>
    <button
      class="icon-btn"
      aria-label={t(lang, "closeDialog")}
      onclick={() => (about.open = false)}
      use:tip={t(lang, "closeDialog")}
    >
      <X size={16} strokeWidth={1.75} />
    </button>
  </header>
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
</dialog>
