<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import Pause from "@lucide/svelte/icons/pause";
  import PencilLine from "@lucide/svelte/icons/pencil-line";
  import Play from "@lucide/svelte/icons/play";
  import Plus from "@lucide/svelte/icons/plus";
  import Save from "@lucide/svelte/icons/save";
  import { clipName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import ClipMaker from "./ClipMaker.svelte";
  import { download } from "./download";
  import MotionList from "./MotionList.svelte";
  import OpenFile from "./OpenFile.svelte";
  import { say } from "./shared.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const clips = $derived(viewer.figure.clips);
  let problem = $state(""); // why the last file chosen could not be opened

  // the arrow keys only move; Enter, Space and a click play the move, or pause and play the one chosen
  const play = (key: string) => (viewer.figure.clip === key ? viewer.togglePlay() : viewer.selectClip(key));

  function save() {
    const { name, text } = viewer.figure.motion.saveFile();
    download(name, text);
    say(t(lang, "saySaved", { name }));
  }
</script>

<MotionList {viewer} kind="clips" shown={viewer.figure.clip} {problem} onactivate={play}>
  {#snippet above()}
    {#if viewer.maker.making}
      <ClipMaker {viewer} />
    {/if}
  {/snippet}
  {#snippet row(key: string)}
    <!-- the chosen move plays and pauses here as well as in the player -->
    {#if viewer.figure.clip === key && viewer.playing}
      <Pause size={14} fill="currentColor" strokeWidth={0} />
    {:else}
      <Play size={14} fill="currentColor" strokeWidth={0} />
    {/if}
    {clipName(lang, key)}
    <span class="meta num">{clips[key].duration.toFixed(1)} {t(lang, "seconds")}</span>
  {/snippet}
  {#snippet below()}
    <p class="hint">{t(lang, "movesHint")}</p>
  {/snippet}
</MotionList>
<div class="tab-foot files rows">
  <button
    class="btn"
    onclick={() => viewer.maker.makeClip()}
    {@attach fromAction(tip, () => ({ note: t(lang, "newMoveHint") }))}
  >
    <Plus size={15} strokeWidth={1.75} />{t(lang, "newMove")}
  </button>
  <button
    class="btn"
    disabled={!viewer.figure.clip || viewer.figure.clip === viewer.maker.madeKey}
    onclick={() => viewer.maker.makeClip(viewer.figure.clip)}
    {@attach fromAction(tip, () => ({ note: t(lang, "editMoveHint") }))}
  >
    <PencilLine size={15} strokeWidth={1.75} />{t(lang, "editMove")}
  </button>
  <div class="file-actions">
    <OpenFile {viewer} onproblem={(text) => (problem = text)} />
    <button
      class="btn"
      disabled={!viewer.figure.motion.savable}
      onclick={save}
      {@attach fromAction(tip, () => ({ note: t(lang, "saveFileHint") }))}
    >
      <Save size={15} strokeWidth={1.75} />{t(lang, "saveFile")}
    </button>
  </div>
</div>
