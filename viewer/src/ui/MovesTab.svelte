<script lang="ts">
  import Pause from "@lucide/svelte/icons/pause";
  import PencilLine from "@lucide/svelte/icons/pencil-line";
  import Play from "@lucide/svelte/icons/play";
  import Plus from "@lucide/svelte/icons/plus";
  import Save from "@lucide/svelte/icons/save";
  import { clipName, t } from "../i18n";
  import type { Origin, Viewer } from "../state.svelte";
  import ClipMaker from "./ClipMaker.svelte";
  import { download } from "./download";
  import Shelf from "./Shelf.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the clip being made on top, then every clip under where it comes from: the open file, each file of the library,
  // the examples
  const clips = $derived(viewer.clips);
  const origins = $derived(viewer.origins.filter((o) => o.clips.length || o.problem));
  const file = $derived(origins.find((o) => o.id === "file"));
  const shelves = $derived(origins.filter((o) => o.id !== "file" && o.id !== "examples"));
  const examples = $derived(origins.find((o) => o.id === "examples"));

  function save() {
    const { name, text } = viewer.saveFile();
    download(name, text);
  }
</script>

{#snippet entries(origin: Origin)}
  {#each origin.clips as key (key)}
    {@const on = viewer.clip === key}
    <!-- the chosen move plays and pauses here as well as in the player -->
    <button class="choice" aria-pressed={on} onclick={() => (on ? viewer.togglePlay() : viewer.selectClip(key))}>
      {#if on && viewer.playing}
        <Pause size={14} fill="currentColor" strokeWidth={0} />
      {:else}
        <Play size={14} fill="currentColor" strokeWidth={0} />
      {/if}
      {clipName(lang, key)}
      <span class="meta num">{clips[key].duration.toFixed(1)} {t(lang, "seconds")}</span>
    </button>
  {/each}
  {#each origin.clips.filter((key) => viewer.failed.clips[key]) as key (key)}
    <p class="hint list-note">
      {t(lang, "cannotPlace", { name: clipName(lang, key), reason: viewer.failed.clips[key] })}
    </p>
  {/each}
{/snippet}

<div class="scroll">
  {#if viewer.making}
    <ClipMaker {viewer} />
  {/if}
  <div class="choices">
    {#if file}
      <div class="list-head"><span class="file-name" title={file.name}>{file.name}</span></div>
      {@render entries(file)}
    {/if}
    {#if shelves.length}
      <div class="list-head"><span>{t(lang, "library")}</span></div>
      {#each shelves as shelf (shelf.id)}
        <Shelf
          id="moves {shelf.id}"
          name={shelf.name}
          count={shelf.clips.length}
          problem={shelf.problem}
          shows={viewer.clip !== null && shelf.clips.includes(viewer.clip)}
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
  <p class="hint">{t(lang, "movesHint")}</p>
</div>
<div class="tab-foot rows">
  <button class="btn" title={t(lang, "newMoveHint")} onclick={() => viewer.makeClip()}>
    <Plus size={15} strokeWidth={1.75} />{t(lang, "newMove")}
  </button>
  <button
    class="btn"
    title={t(lang, "editMoveHint")}
    disabled={!viewer.clip || viewer.clip === viewer.madeKey}
    onclick={() => viewer.makeClip(viewer.clip)}
  >
    <PencilLine size={15} strokeWidth={1.75} />{t(lang, "editMove")}
  </button>
  <button class="btn wide" title={t(lang, "saveFileHint")} disabled={!viewer.savable} onclick={save}>
    <Save size={15} strokeWidth={1.75} />{t(lang, "saveFile")}
  </button>
</div>
