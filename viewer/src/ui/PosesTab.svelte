<script lang="ts">
  import { poseName, t } from "../i18n";
  import type { Origin, Viewer } from "../state.svelte";
  import Shelf from "./Shelf.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // every pose under where it comes from: the open file, each file of the library, the examples
  const origins = $derived(viewer.origins.filter((o) => o.poses.length || o.problem));
  const file = $derived(origins.find((o) => o.id === "file"));
  const shelves = $derived(origins.filter((o) => o.id !== "file" && o.id !== "examples"));
  const examples = $derived(origins.find((o) => o.id === "examples"));
  const shown = $derived(viewer.clip ? null : viewer.pose);
</script>

{#snippet entries(origin: Origin)}
  {#each origin.poses as key (key)}
    <button class="choice" aria-pressed={shown === key} onclick={() => viewer.selectPose(key)}>
      {poseName(lang, key)}
    </button>
  {/each}
  {#each origin.poses.filter((key) => viewer.failed.poses[key]) as key (key)}
    <p class="hint list-note">
      {t(lang, "cannotPlace", { name: poseName(lang, key), reason: viewer.failed.poses[key] })}
    </p>
  {/each}
  {#if origin.hung.length}
    <p class="hint list-note">
      {t(lang, "hangNote", { poses: origin.hung.map((key) => poseName(lang, key)).join(", ") })}
    </p>
  {/if}
{/snippet}

<div class="scroll">
  <div class="choices">
    {#if file}
      <div class="list-head"><span class="file-name" title={file.name}>{file.name}</span></div>
      {@render entries(file)}
    {/if}
    {#if shelves.length}
      <div class="list-head"><span>{t(lang, "library")}</span></div>
      {#each shelves as shelf (shelf.id)}
        <Shelf
          id="poses {shelf.id}"
          name={shelf.name}
          count={shelf.poses.length}
          problem={shelf.problem}
          shows={shown !== null && shelf.poses.includes(shown)}
          {lang}
        >
          {@render entries(shelf)}
        </Shelf>
      {/each}
    {/if}
    {#if examples}
      {#if file || shelves.length}
        <div class="list-head"><span>{t(lang, "examples")}</span></div>
      {/if}
      {@render entries(examples)}
    {/if}
  </div>
</div>
