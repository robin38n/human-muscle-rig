<script lang="ts">
  import X from "@lucide/svelte/icons/x";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { help, hintSeen } from "./shared.svelte";
  import { keyRows, onMac } from "./stagekeys";
  import { tip } from "./tip";

  // Every key of the lists, the stage, the view and editing, opened by "?" on the stage and by the keyboard button in
  // the panel's head: a modal dialog, which Escape closes and which gives focus back to where it was.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const sections = keyRows(onMac());
  let dialog: HTMLDialogElement | undefined = $state();
  let from: Element | null = null;

  $effect(() => {
    if (!dialog) return;
    if (help.open && !dialog.open) {
      from = document.activeElement;
      dialog.showModal();
      hintSeen(); // the hint that points here has done its work
    } else if (!help.open && dialog.open) dialog.close();
  });

  function closed() {
    help.open = false;
    if (from instanceof HTMLElement && from.isConnected) from.focus();
    from = null;
  }
</script>

<dialog class="keys-help" bind:this={dialog} aria-labelledby="keys-help-title" onclose={closed}>
  <header>
    <h2 id="keys-help-title">{t(lang, "keysHelp")}</h2>
    <button
      class="icon-btn"
      aria-label={t(lang, "closeDialog")}
      onclick={() => (help.open = false)}
      use:tip={t(lang, "closeDialog")}
    >
      <X size={16} strokeWidth={1.75} />
    </button>
  </header>
  <div class="key-sections">
    {#each sections as section (section.title)}
      <section>
        <h3>{t(lang, section.title)}</h3>
        {#if section.note}<p class="hint">{t(lang, section.note)}</p>{/if}
        <dl>
          {#each section.rows as row (row.label)}
            <dt>
              {#each row.keys as key, i (i)}<kbd>{key}</kbd>{/each}
            </dt>
            <dd>{t(lang, row.label)}</dd>
          {/each}
        </dl>
      </section>
    {/each}
  </div>
  <p class="hint">{t(lang, "helpTab")}</p>
</dialog>
