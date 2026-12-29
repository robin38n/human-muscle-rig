<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import { anchorLabel, anchorName, t } from "../i18n";
  import type { Lang } from "../engine/meta";
  import { tip } from "./tip";

  let {
    lang,
    anchors,
    letting,
    set,
  }: {
    lang: Lang;
    anchors: string[];
    letting: string[];
    set: (anchor: string, on: boolean) => void;
  } = $props();

  const rows = $derived.by(() => {
    const out: { name: string; r?: string; l?: string; alone?: string }[] = [];
    for (const anchor of anchors) {
      const pair = anchor.match(/^(.*)_([rl])$/);
      const name = pair ? pair[1] : anchor;
      const row = out.find((r) => r.name === name) ?? out[out.push({ name }) - 1];
      if (pair) row[pair[2] as "r" | "l"] = anchor;
      else row.alone = anchor;
    }
    return out;
  });
</script>

<span class="col">{t(lang, "letsGo")}</span>
<span class="col">{t(lang, "right")}</span>
<span class="col">{t(lang, "left")}</span>
{#each rows as row (row.name)}
  <span class="name">{anchorName(lang, row.name)}</span>
  {#each row.alone ? [row.alone] : [row.r, row.l] as anchor, i (i)}
    {#if anchor}
      {const on = $derived(letting.includes(anchor))}
      {const label = $derived(anchorLabel(lang, anchor))}
      <button
        class={["side", { wide: !!row.alone }]}
        aria-label={t(lang, "letsGoRow", { anchor: label })}
        aria-pressed={on}
        onclick={() => set(anchor, !on)}
        {@attach fromAction(tip, () => ({ note: t(lang, on ? "letsGoOff" : "letsGoOn", { anchor: label }) }))}
      >
        {row.alone ? t(lang, "letsGo") : i === 0 ? "R" : "L"}
      </button>
    {:else}
      <span></span>
    {/if}
  {/each}
{/each}
