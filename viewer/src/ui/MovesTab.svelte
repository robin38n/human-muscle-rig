<script lang="ts">
  import Pause from "@lucide/svelte/icons/pause";
  import PencilLine from "@lucide/svelte/icons/pencil-line";
  import Play from "@lucide/svelte/icons/play";
  import Plus from "@lucide/svelte/icons/plus";
  import Save from "@lucide/svelte/icons/save";
  import type { Clip } from "../engine/meta";
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import ClipMaker from "./ClipMaker.svelte";
  import { download } from "./download";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the clip being made on top, then the opened file's clips, the library's and the examples they leave as they are
  const making = $derived(viewer.making?.name);
  const mine = $derived((viewer.opened?.clips ?? []).filter((c) => c.name !== making));
  const shelves = $derived(
    viewer.shelves
      .map((s) => ({ ...s, clips: s.clips.filter((c) => c.name !== making) }))
      .filter((s) => s.clips.length || s.hiddenClips.length || s.problem),
  );
  const clips = $derived(
    viewer.meta.clips.filter((c) => c.name !== making && !viewer.opened?.clips.some((m) => m.name === c.name)),
  );

  function save() {
    const { name, text } = viewer.saveFile();
    download(name, text);
  }
</script>

{#snippet choice(clip: Clip)}
  {@const on = viewer.clip === clip.name}
  <!-- the chosen move plays and pauses here as well as in the player -->
  <button class="choice" aria-pressed={on} onclick={() => (on ? viewer.togglePlay() : viewer.selectClip(clip.name))}>
    {#if on && viewer.playing}
      <Pause size={14} fill="currentColor" strokeWidth={0} />
    {:else}
      <Play size={14} fill="currentColor" strokeWidth={0} />
    {/if}
    {clipName(lang, clip.name)}
    <span class="meta num">{clip.duration.toFixed(1)} {t(lang, "seconds")}</span>
  </button>
{/snippet}

{#snippet failures(clips: Clip[])}
  {#each clips.filter((c) => viewer.failed.clips[c.name]) as clip (clip.name)}
    <p class="hint list-note">
      {t(lang, "cannotPlace", { name: clipName(lang, clip.name), reason: viewer.failed.clips[clip.name] })}
    </p>
  {/each}
{/snippet}

<div class="scroll">
  {#if viewer.making}
    <ClipMaker {viewer} />
  {/if}
  <div class="choices">
    {#if viewer.opened && mine.length}
      <div class="list-head"><span class="file-name" title={viewer.opened.name}>{viewer.opened.name}</span></div>
      {#each mine as clip (clip.name)}
        {@render choice(clip)}
      {/each}
      {@render failures(mine)}
    {/if}
    {#each shelves as shelf (shelf.name)}
      <div class="list-head"><span class="file-name" title={shelf.name}>{shelf.name}</span></div>
      {#if shelf.problem}
        <p class="hint list-note">{t(lang, "cannotShow", { reason: shelf.problem })}</p>
      {/if}
      {#each shelf.clips as clip (clip.name)}
        {@render choice(clip)}
      {/each}
      {@render failures(shelf.clips)}
      {#if shelf.hiddenClips.length}
        <p class="hint list-note">{t(lang, "hiddenNames", { names: shelf.hiddenClips.join(", ") })}</p>
      {/if}
    {/each}
    {#if (viewer.opened && mine.length) || shelves.length}
      <div class="list-head"><span>{t(lang, "examples")}</span></div>
    {/if}
    {#each clips as clip (clip.name)}
      {@render choice(clip)}
    {/each}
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
    disabled={!viewer.clip || viewer.clip === making}
    onclick={() => viewer.makeClip(viewer.clip)}
  >
    <PencilLine size={15} strokeWidth={1.75} />{t(lang, "editMove")}
  </button>
  <button class="btn wide" title={t(lang, "saveFileHint")} disabled={!viewer.savable} onclick={save}>
    <Save size={15} strokeWidth={1.75} />{t(lang, "saveFile")}
  </button>
</div>
