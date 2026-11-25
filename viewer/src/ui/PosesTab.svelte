<script lang="ts">
  import { poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the opened file's poses first, then the library's, then the examples they leave as they are
  const mine = $derived(Object.keys(viewer.opened?.poses ?? {}));
  const shelves = $derived(viewer.shelves.filter((s) => s.poses.length || s.hiddenPoses.length || s.problem));
  const poses = $derived(Object.keys(viewer.meta.poses).filter((name) => !viewer.opened?.poses[name]));
  const hung = $derived(Object.keys(viewer.opened?.hung ?? {}));
</script>

{#snippet choice(name: string)}
  <button class="choice" aria-pressed={viewer.pose === name && !viewer.clip} onclick={() => viewer.selectPose(name)}>
    {poseName(lang, name)}
  </button>
{/snippet}

{#snippet hangNote(names: string[])}
  {#if names.length}
    <p class="hint list-note">
      {t(lang, "hangNote", { poses: names.map((name) => poseName(lang, name)).join(", ") })}
    </p>
  {/if}
{/snippet}

<div class="scroll">
  <div class="choices">
    {#if viewer.opened}
      <div class="list-head"><span class="file-name" title={viewer.opened.name}>{viewer.opened.name}</span></div>
      {#each mine as name (name)}
        {@render choice(name)}
      {/each}
      {@render hangNote(hung)}
    {/if}
    {#each shelves as shelf (shelf.name)}
      <div class="list-head"><span class="file-name" title={shelf.name}>{shelf.name}</span></div>
      {#if shelf.problem}
        <p class="hint list-note">{t(lang, "cannotShow", { reason: shelf.problem })}</p>
      {/if}
      {#each shelf.poses as name (name)}
        {@render choice(name)}
      {/each}
      {@render hangNote(shelf.hung)}
      {#if shelf.hiddenPoses.length}
        <p class="hint list-note">{t(lang, "hiddenNames", { names: shelf.hiddenPoses.join(", ") })}</p>
      {/if}
    {/each}
    {#if viewer.opened || shelves.length}
      <div class="list-head"><span>{t(lang, "examples")}</span></div>
    {/if}
    {#each poses as name (name)}
      {@render choice(name)}
    {/each}
  </div>
</div>
