<script lang="ts">
  import FolderOpen from "@lucide/svelte/icons/folder-open";
  import Save from "@lucide/svelte/icons/save";
  import Waypoints from "@lucide/svelte/icons/waypoints";
  import X from "@lucide/svelte/icons/x";
  import { poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { download } from "./download";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the opened file's poses first, then the examples it leaves as they are
  const mine = $derived(Object.keys(viewer.opened?.poses ?? {}));
  const poses = $derived(Object.keys(viewer.meta.poses).filter((name) => !viewer.opened?.poses[name]));
  const hung = $derived(Object.keys(viewer.opened?.hung ?? {}));
  let input: HTMLInputElement | undefined = $state();
  let problem = $state(""); // why the last file chosen could not be opened

  async function choose() {
    const file = input?.files?.[0];
    if (!file) return;
    input!.value = ""; // the same file can be chosen again
    try {
      viewer.openFile(await file.text(), file.name);
      problem = "";
    } catch (error) {
      problem = t(lang, "openFailed", { name: file.name, reason: (error as Error).message });
    }
  }

  function save() {
    const { name, text } = viewer.saveFile();
    download(name, text);
  }
</script>

<div class="scroll">
  {#if problem}
    <p class="hint file-problem">{problem}</p>
  {/if}
  <div class="choices">
    {#if viewer.angles}
      <button class="choice" aria-pressed="true" onclick={() => viewer.setTab("joints")}>
        {t(lang, "custom")}
        <span class="meta">{t(lang, "editInJoints")}</span>
      </button>
    {/if}
    {#if viewer.opened}
      <div class="list-head">
        <span class="file-name" title={viewer.opened.name}>{viewer.opened.name}</span>
        <button
          class="icon-btn"
          aria-label={t(lang, "closeFile")}
          title={t(lang, "closeFile")}
          onclick={() => viewer.closeFile()}
        >
          <X size={14} />
        </button>
      </div>
      {#each mine as name (name)}
        <button
          class="choice"
          aria-pressed={viewer.pose === name && !viewer.clip}
          onclick={() => viewer.selectPose(name)}
        >
          {poseName(lang, name)}
        </button>
      {/each}
      {#if hung.length}
        <p class="hint list-note">
          {t(lang, "hangNote", { poses: hung.map((name) => poseName(lang, name)).join(", ") })}
        </p>
      {/if}
      <div class="list-head"><span>{t(lang, "examples")}</span></div>
    {/if}
    {#each poses as name (name)}
      <button
        class="choice"
        aria-pressed={viewer.pose === name && !viewer.clip}
        onclick={() => viewer.selectPose(name)}
      >
        {poseName(lang, name)}
      </button>
    {/each}
  </div>
</div>
<div class="tab-foot rows">
  <input type="file" accept=".json,application/json" hidden bind:this={input} onchange={choose} />
  <button class="btn" title={t(lang, "openFileHint")} onclick={() => input?.click()}>
    <FolderOpen size={15} strokeWidth={1.75} />{t(lang, "openFile")}
  </button>
  <button class="btn" title={t(lang, "saveFileHint")} disabled={!viewer.angles && !viewer.opened} onclick={save}>
    <Save size={15} strokeWidth={1.75} />{t(lang, "saveFile")}
  </button>
  <button class="btn wide" onclick={() => viewer.setTab("joints")}>
    <Waypoints size={15} strokeWidth={1.75} />{t(lang, "toJoints")}
  </button>
</div>
