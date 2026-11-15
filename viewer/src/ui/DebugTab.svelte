<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { copyText } from "./copy";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const names = $derived(new Map(viewer.meta.structures.map((s) => [s.id, s.names[viewer.lang] ?? s.names.en])));
  let text = $state("");
  let status: "idle" | "copied" | "failed" = $state("idle");

  async function copy() {
    text = viewer.stateText();
    status = (await copyText(text)) ? "copied" : "failed";
    setTimeout(() => (status = "idle"), 2000);
  }
</script>

<p class="muted">{t(lang, "debugIntro")}</p>
<button onclick={copy}>{status === "copied" ? t(lang, "copied") : t(lang, "copyState")}</button>

<label class="switch">
  <input type="checkbox" bind:checked={viewer.marking} />
  {t(lang, "markPoints")}
</label>
{#if viewer.marking}
  <p class="muted">{t(lang, "markHint")}</p>
{/if}
{#if viewer.marks.length}
  <ol class="marks">
    {#each viewer.marks as mark, i (i)}
      <li>
        {names.get(mark.structure) ?? mark.structure}
        <button class="icon" aria-label={t(lang, "remove")} onclick={() => viewer.removeMark(i)}>✕</button>
      </li>
    {/each}
  </ol>
  <button class="link" onclick={() => (viewer.marks = [])}>{t(lang, "clearMarks")}</button>
{:else}
  <p class="muted">{t(lang, "noMarks")}</p>
{/if}

{#if text}
  {#if status === "failed"}
    <p class="muted">{t(lang, "copyFailed")}</p>
  {/if}
  <textarea class="state" readonly rows="16" aria-label="State">{text}</textarea>
{/if}
