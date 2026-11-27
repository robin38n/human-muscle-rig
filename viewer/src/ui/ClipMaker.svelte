<script lang="ts">
  import ArrowDown from "@lucide/svelte/icons/arrow-down";
  import ArrowUp from "@lucide/svelte/icons/arrow-up";
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import Import from "@lucide/svelte/icons/import";
  import ListPlus from "@lucide/svelte/icons/list-plus";
  import Pause from "@lucide/svelte/icons/pause";
  import Play from "@lucide/svelte/icons/play";
  import Trash from "@lucide/svelte/icons/trash";
  import X from "@lucide/svelte/icons/x";
  import { keyTime } from "../engine/making";
  import { fallback, poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import ReachRows from "./ReachRows.svelte";

  // The clip being made: its name, its keys (each goes to its pose), the chosen key's time, place and the limbs that reach
  // there, the own pose put back into it or added as a key, and whether the clip loops and on what equipment.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const making = $derived(viewer.making!);
  const keys = $derived(making.clip.keys);
  const k = $derived(viewer.key !== null && keys[viewer.key] ? viewer.key : null);
  const last = $derived(keys.length - 1);
  const shown = $derived(viewer.clip !== null && viewer.clip === viewer.madeKey);
  const playLabel = $derived(t(lang, shown && viewer.playing ? "pause" : "play"));
  // the next key: where the clip shown stands, else a second after the last key
  const next = $derived(
    shown && !viewer.playing ? keyTime(viewer.time) : keys.length ? keyTime(keys[last].time + 1) : 0,
  );
  let typed = $state<number | null>(null); // a time typed for the next key
  const setups = $derived(viewer.setupNames);
  // seconds as typed, with a point or a comma; NaN for anything else
  const seconds = (text: string) => (/^\s*\d*[.,]?\d+\s*$/.test(text) ? Number(text.replace(",", ".")) : NaN);
  const name = (input: string) =>
    input
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9_]+/g, "_");

  function play() {
    if (shown) viewer.togglePlay();
    else viewer.selectClip(viewer.madeKey);
  }
  function add() {
    viewer.addKey(typed ?? next);
    typed = null;
  }
</script>

<section class="maker">
  <div class="maker-head">
    <button class="icon-btn" aria-label={playLabel} title={playLabel} disabled={!viewer.made} onclick={play}>
      {#if shown && viewer.playing}
        <Pause size={14} fill="currentColor" strokeWidth={0} />
      {:else}
        <Play size={14} fill="currentColor" strokeWidth={0} />
      {/if}
    </button>
    <input
      class="field"
      value={making.name}
      spellcheck="false"
      aria-label={t(lang, "moveName")}
      title={t(lang, "moveName")}
      onchange={(e) => {
        viewer.renameClip(name(e.currentTarget.value));
        e.currentTarget.value = viewer.making!.name;
      }}
    />
    {#if viewer.made}
      <span class="meta num">{viewer.made.duration.toFixed(1)} {t(lang, "seconds")}</span>
    {/if}
    <button
      class="icon-btn"
      aria-label={t(lang, "endMove")}
      title={t(lang, "endMove")}
      onclick={() => viewer.endClip()}
    >
      <X size={14} />
    </button>
  </div>

  <div class="list-head"><span>{t(lang, "keys")}</span></div>
  {#if keys.length}
    <ol class="choices keys">
      {#each keys as key, i (i)}
        <li>
          <button class="choice" aria-pressed={k === i} onclick={() => viewer.goToKey(i)}>
            <span class="num at">{key.time.toFixed(2)} {t(lang, "seconds")}</span>
            <span class="pose-name">{poseName(lang, key.pose)}</span>
            {#if key.pass}<span class="meta">{t(lang, "passes")}</span>{/if}
          </button>
        </li>
      {/each}
    </ol>
  {:else}
    <p class="hint">{t(lang, "noKeys")}</p>
  {/if}

  {#if k !== null}
    {@const key = keys[k]}
    <div class="key-tools">
      <input
        class="field num"
        inputmode="decimal"
        value={key.time.toFixed(2)}
        aria-label={t(lang, "keyTime")}
        title={t(lang, "keyTime")}
        onchange={(e) => {
          viewer.setKeyTime(k, seconds(e.currentTarget.value));
          e.currentTarget.value = (viewer.making!.clip.keys[viewer.key ?? k]?.time ?? key.time).toFixed(2);
        }}
      />
      <span class="unit">{t(lang, "seconds")}</span>
      <label class="check-label" title={t(lang, "passesHint")}>
        <input
          class="check"
          type="checkbox"
          checked={!!key.pass}
          disabled={k === 0 || k === last}
          onchange={(e) => viewer.setKeyPass(k, e.currentTarget.checked)}
        />
        {t(lang, "passes")}
      </label>
      <span class="tools">
        <button
          class="icon-btn"
          aria-label={t(lang, "earlier")}
          title={t(lang, "earlier")}
          disabled={k === 0}
          onclick={() => viewer.moveKey(k, -1)}
        >
          <ArrowUp size={15} strokeWidth={1.75} />
        </button>
        <button
          class="icon-btn"
          aria-label={t(lang, "later")}
          title={t(lang, "later")}
          disabled={k === last}
          onclick={() => viewer.moveKey(k, 1)}
        >
          <ArrowDown size={15} strokeWidth={1.75} />
        </button>
        <button
          class="icon-btn"
          aria-label={t(lang, "removeKey")}
          title={t(lang, "removeKey")}
          onclick={() => viewer.removeKey(k)}
        >
          <Trash size={15} strokeWidth={1.75} />
        </button>
      </span>
    </div>
  {/if}

  {#if k !== null}
    <div class="anchors key-reach">
      <ReachRows
        {lang}
        legs={viewer.legs}
        arms={viewer.arms}
        reaching={viewer.keyReach(k)}
        can={(joint) => viewer.canKeyReach(k, joint)}
        set={(joint, on) => viewer.setKeyReach(k, joint, on)}
      />
    </div>
  {/if}

  <div class="key-add">
    <button
      class="btn"
      title={t(lang, "putBackHint")}
      disabled={k === null || !viewer.angles}
      onclick={() => viewer.putBack()}
    >
      <Import size={15} strokeWidth={1.75} />{t(lang, "putBack")}
    </button>
    <button class="btn" title={t(lang, "addKeyHint")} onclick={add}>
      <ListPlus size={15} strokeWidth={1.75} />{t(lang, "addKey")}
    </button>
    <input
      class="field num"
      inputmode="decimal"
      value={(typed ?? next).toFixed(2)}
      aria-label={t(lang, "addAt")}
      title={t(lang, "addAt")}
      onchange={(e) => {
        const at = seconds(e.currentTarget.value);
        typed = Number.isFinite(at) ? keyTime(at) : null;
        e.currentTarget.value = (typed ?? next).toFixed(2);
      }}
    />
    <span class="unit">{t(lang, "seconds")}</span>
  </div>

  <label class="switch-row">
    {t(lang, "loops")}
    <input
      class="switch"
      type="checkbox"
      checked={!!making.clip.loop}
      onchange={(e) => viewer.setClipLoop(e.currentTarget.checked)}
    />
  </label>
  <div class="setting-row">
    <span>{t(lang, "equipment")}</span>
    <label class="select" class:on={!!making.clip.setup}>
      <select
        aria-label={t(lang, "equipment")}
        value={making.clip.setup ?? ""}
        onchange={(e) => viewer.setClipSetup(e.currentTarget.value || null)}
      >
        <option value="">{t(lang, "noEquipment")}</option>
        {#each setups as setup (setup)}
          <option value={setup}>{fallback(setup)}</option>
        {/each}
      </select>
      <span class="shown">{making.clip.setup ? fallback(making.clip.setup) : t(lang, "noEquipment")}</span>
      <ChevronDown size={12} />
    </label>
  </div>

  {#if viewer.madeProblem}
    <p class="hint file-problem">{t(lang, "cannotPlay", { reason: viewer.madeProblem })}</p>
  {:else if keys.length < 2}
    <p class="hint">{t(lang, "needKeys")}</p>
  {/if}
  <p class="hint">{t(lang, "makeHint")}</p>
</section>
