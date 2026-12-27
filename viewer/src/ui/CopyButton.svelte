<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import Check from "@lucide/svelte/icons/check";
  import Copy from "@lucide/svelte/icons/copy";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import { copyText } from "./copy";
  import { say } from "./shared.svelte";
  import { tip } from "./tip";

  let {
    lang,
    label,
    text,
    primary = false,
    hint,
    ondone,
  }: {
    lang: Lang;
    label: string;
    text: () => string;
    primary?: boolean;
    hint?: string; // what copying gives, as its note

    /** Called with whether the clipboard took the text. */
    ondone?: (ok: boolean, text: string) => void;
  } = $props();

  let copied = $state(false);
  let timer: ReturnType<typeof setTimeout> | undefined;

  async function copy() {
    const value = text();
    const ok = await copyText(value);
    clearTimeout(timer);
    copied = ok;
    if (ok) timer = setTimeout(() => (copied = false), 2000);
    say(t(lang, ok ? "copied" : "copyFailed"));
    ondone?.(ok, value);
  }
</script>

<button class={["btn", { primary }]} onclick={copy} {@attach fromAction(tip, () => ({ note: hint }))}>
  {#if copied}
    <Check size={15} />{t(lang, "copied")}
  {:else}
    <Copy size={15} />{label}
  {/if}
</button>
