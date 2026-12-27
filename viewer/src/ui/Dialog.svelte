<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import X from "@lucide/svelte/icons/x";
  import type { Snippet } from "svelte";
  import { t } from "../i18n";
  import type { Lang } from "../engine/meta";
  import { tip } from "./tip";

  // A modal dialog that `of.open` shows: Escape and its cross close it, and focus goes back to where it was.
  let {
    lang,
    of,
    kind,
    title,
    onopen,
    children,
  }: {
    lang: Lang;
    of: { open: boolean };
    kind: "keys-help" | "about";
    title: Snippet;
    onopen?: () => void;
    children: Snippet;
  } = $props();
  let dialog: HTMLDialogElement | undefined = $state();
  let from: Element | null = null;

  $effect(() => {
    if (!dialog) return;
    if (of.open && !dialog.open) {
      from = document.activeElement;
      dialog.showModal();
      onopen?.();
    } else if (!of.open && dialog.open) dialog.close();
  });

  function closed() {
    of.open = false;
    if (from instanceof HTMLElement && from.isConnected) from.focus();
    from = null;
  }
</script>

<dialog class={kind} bind:this={dialog} aria-labelledby="{kind}-title" onclose={closed}>
  <header>
    <h2 id="{kind}-title">{@render title()}</h2>
    <button
      class="icon-btn"
      aria-label={t(lang, "closeDialog")}
      onclick={() => (of.open = false)}
      {@attach fromAction(tip, () => t(lang, "closeDialog"))}
    >
      <X size={16} strokeWidth={1.75} />
    </button>
  </header>
  {@render children()}
</dialog>
