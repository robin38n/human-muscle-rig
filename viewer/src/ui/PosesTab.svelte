<script lang="ts">
  import { poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { copyText } from "./copy";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const poses = $derived(Object.keys(viewer.meta.poses));
  let status: "idle" | "copied" | "failed" = $state("idle");
  let fallback = $state("");

  async function copy() {
    const text = viewer.poseText();
    status = (await copyText(text)) ? "copied" : "failed";
    fallback = status === "failed" ? text : "";
    setTimeout(() => (status = "idle"), 2000);
  }
</script>

<label class="switch">
  <input type="checkbox" checked={viewer.editing} onchange={(e) => viewer.setEditing(e.currentTarget.checked)} />
  {t(lang, "editPose")}
</label>
{#if viewer.editing}
  <p class="muted">{t(lang, "editHint")}</p>
  <button onclick={copy}>{status === "copied" ? t(lang, "copied") : t(lang, "copyAngles")}</button>
  {#if fallback}
    <p class="muted">{t(lang, "copyFailed")}</p>
    <textarea readonly rows="8">{fallback}</textarea>
  {/if}
{/if}

<div class="cards">
  {#if viewer.angles}
    <button class="card on" aria-pressed="true">{t(lang, "custom")}</button>
  {/if}
  {#each poses as name (name)}
    {@const on = viewer.pose === name && !viewer.clip}
    <button class="card" class:on aria-pressed={on} onclick={() => viewer.selectPose(name)}
      >{poseName(lang, name)}</button
    >
  {/each}
</div>
