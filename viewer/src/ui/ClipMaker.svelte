<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import ArrowDown from "@lucide/svelte/icons/arrow-down";
  import ArrowUp from "@lucide/svelte/icons/arrow-up";
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import Import from "@lucide/svelte/icons/import";
  import ListPlus from "@lucide/svelte/icons/list-plus";
  import Pause from "@lucide/svelte/icons/pause";
  import Play from "@lucide/svelte/icons/play";
  import Trash from "@lucide/svelte/icons/trash";
  import X from "@lucide/svelte/icons/x";
  import { untrack } from "svelte";
  import { type LetGoNo, type LetGoRefused, keyTime } from "../engine/making";
  import { type Key, anchorLabel, fallback, poseName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { clipName } from "../state/making.svelte";
  import LetGoRows from "./LetGoRows.svelte";
  import ReachRows from "./ReachRows.svelte";
  import { say } from "./shared.svelte";
  import { tip } from "./tip";
  import { refusal, seconds } from "./times";

  // The clip being made: its name, its keys (each goes to its pose), the chosen key's time, place, the limbs that reach
  // and the places it lets go of there, the own pose put back into it or added as a key, and whether the clip loops and
  // on what equipment.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const making = $derived(viewer.maker.making!);
  const keys = $derived(making.clip.keys);
  const k = $derived(viewer.maker.key !== null && keys[viewer.maker.key] ? viewer.maker.key : null);
  const last = $derived(keys.length - 1);
  const shown = $derived(viewer.figure.clip !== null && viewer.figure.clip === viewer.maker.madeKey);
  const playLabel = $derived(t(lang, shown && viewer.playing ? "pause" : "play"));
  // the next key: where the clip shown stands, else a second after the last key
  const next = $derived(
    shown && !viewer.playing ? keyTime(viewer.figure.time) : keys.length ? keyTime(keys[last].time + 1) : 0,
  );
  let typed = $state<number | null>(null); // a time typed for the next key
  const setups = $derived(viewer.figure.motion.setupNames);

  function play() {
    if (shown) viewer.togglePlay();
    else viewer.selectClip(viewer.maker.madeKey);
  }
  function add() {
    viewer.maker.addKey(typed ?? next);
    typed = null;
    if (refused?.field === "add") refused = null;
  }

  // A time refused says why under its field and in the status region, until a time is taken or another key chosen;
  // one taken says nothing.
  let refused = $state<{ field: "key" | "add"; why: NonNullable<ReturnType<typeof refusal>> } | null>(null);
  const why = (field: "key" | "add") =>
    refused?.field === field ? t(lang, refused.why.text, { time: refused.why.time ?? "" }) : "";
  function judge(field: "key" | "add", time: number, after?: number) {
    const no = refusal(time, after);
    refused = no && { field, why: no };
    if (no) say(why(field));
  }
  $effect(() => {
    void k;
    untrack(() => refused?.field === "key" && (refused = null));
  });
  // The places the chosen key holds and those it lets go of, in the metadata's order; what it cannot let go of says why
  // under the rows and in the status region, until it lets go of something or another key is chosen.
  const held = $derived(k === null ? null : viewer.maker.keyHeld(k));
  const letting = $derived(k === null ? [] : viewer.maker.keyLetGo(k));
  const places = $derived.by(() => {
    const order = [...viewer.figure.placer.anchors.keys()];
    return [...new Set([...(held ?? []), ...letting])].sort((a, b) => order.indexOf(a) - order.indexOf(b));
  });
  const NO: Record<LetGoNo, Key> = {
    unknown: "letGoUnknown",
    last: "letGoLast",
    notHeld: "letGoNotHeld",
    cannot: "letGoCannot",
  };
  let stays = $state<{ refused: LetGoRefused; anchor: string } | null>(null);
  const stayWhy = () =>
    stays
      ? t(lang, NO[stays.refused.no], {
          anchor: anchorLabel(lang, stays.anchor),
          reason: stays.refused.reason ?? "",
        })
      : "";
  function letGo(anchor: string, on: boolean) {
    const refused = viewer.maker.setKeyLetGo(k!, anchor, on);
    stays = refused && { refused, anchor };
    if (refused) say(stayWhy());
  }
  $effect(() => {
    void k;
    untrack(() => (stays = null));
  });
  function retime(input: HTMLInputElement, at: number) {
    const time = seconds(input.value);
    viewer.maker.setKeyTime(at, time);
    const key = viewer.maker.making!.clip.keys[viewer.maker.key ?? at];
    judge("key", time, key?.time);
    input.value = (key ?? keys[at]).time.toFixed(2);
  }
</script>

<section class="maker">
  <div class="maker-head">
    <button
      class="icon-btn"
      aria-label={playLabel}
      disabled={!viewer.maker.made}
      onclick={play}
      {@attach fromAction(tip, () => playLabel)}
    >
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
      {@attach fromAction(tip, () => ({ name: t(lang, "moveName"), note: t(lang, "moveNameNote") }))}
      onchange={(e) => {
        viewer.maker.renameClip(clipName(e.currentTarget.value));
        e.currentTarget.value = viewer.maker.making!.name;
      }}
    />
    {#if viewer.maker.made}
      <span class="meta num">{viewer.maker.made.duration.toFixed(1)} {t(lang, "seconds")}</span>
    {/if}
    <button
      class="icon-btn"
      aria-label={t(lang, "endMove")}
      onclick={() => viewer.maker.endClip()}
      {@attach fromAction(tip, () => ({ name: t(lang, "endMove"), note: t(lang, "endMoveNote") }))}
    >
      <X size={14} />
    </button>
  </div>

  <div class="list-head"><span>{t(lang, "keys")}</span></div>
  {#if keys.length}
    <ol class="choices keys">
      {#each keys as key, i (i)}
        <li>
          <button class="choice" aria-pressed={k === i} onclick={() => viewer.maker.goToKey(i)}>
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
    {const key = $derived(keys[k])}
    <div class="key-tools">
      <input
        class="field num"
        inputmode="decimal"
        value={key.time.toFixed(2)}
        aria-label={t(lang, "keyTime")}
        aria-describedby={why("key") ? "key-time-why" : undefined}
        onchange={(e) => retime(e.currentTarget, k)}
        {@attach fromAction(tip, () => t(lang, "keyTime"))}
      />
      <span class="unit">{t(lang, "seconds")}</span>
      <label class="check-label" {@attach fromAction(tip, () => ({ note: t(lang, "passesHint") }))}>
        <input
          class="check"
          type="checkbox"
          checked={!!key.pass}
          disabled={k === 0 || k === last}
          onchange={(e) => viewer.maker.setKeyPass(k, e.currentTarget.checked)}
        />
        {t(lang, "passes")}
      </label>
      <span class="tools">
        <button
          class="icon-btn"
          aria-label={t(lang, "earlier")}
          disabled={k === 0}
          onclick={() => viewer.maker.moveKey(k, -1)}
          {@attach fromAction(tip, () => ({ name: t(lang, "earlier"), note: t(lang, "earlierNote") }))}
        >
          <ArrowUp size={15} strokeWidth={1.75} />
        </button>
        <button
          class="icon-btn"
          aria-label={t(lang, "later")}
          disabled={k === last}
          onclick={() => viewer.maker.moveKey(k, 1)}
          {@attach fromAction(tip, () => ({ name: t(lang, "later"), note: t(lang, "laterNote") }))}
        >
          <ArrowDown size={15} strokeWidth={1.75} />
        </button>
        <button
          class="icon-btn"
          aria-label={t(lang, "removeKey")}
          onclick={() => viewer.maker.removeKey(k)}
          {@attach fromAction(tip, () => t(lang, "removeKey"))}
        >
          <Trash size={15} strokeWidth={1.75} />
        </button>
      </span>
    </div>
    {#if why("key")}
      <p class="hint file-problem" id="key-time-why">{why("key")}</p>
    {/if}
  {/if}

  {#if k !== null}
    <div class="anchors key-reach">
      <ReachRows
        {lang}
        legs={viewer.figure.own.legs}
        arms={viewer.figure.own.arms}
        reaching={viewer.maker.keyReach(k)}
        can={(joint) => viewer.maker.canKeyReach(k, joint)}
        set={(joint, on) => viewer.maker.setKeyReach(k, joint, on)}
      />
    </div>
    {#if keys.length > 1}
      {#if places.length}
        <div
          class="anchors key-letgo"
          role="group"
          aria-label={t(lang, "letsGo")}
          aria-describedby={stays ? "key-letgo-why" : undefined}
        >
          <LetGoRows {lang} anchors={places} {letting} set={letGo} />
        </div>
      {:else}
        <p class="hint">{t(lang, held ? "letGoNothing" : "letGoUnknown")}</p>
      {/if}
      {#if stays}
        <p class="hint file-problem" id="key-letgo-why">{stayWhy()}</p>
      {/if}
    {/if}
  {/if}

  <div class="key-add">
    <button
      class="btn"
      disabled={k === null || !viewer.figure.own.angles}
      onclick={() => viewer.maker.putBack()}
      {@attach fromAction(tip, () => ({ note: t(lang, "putBackHint") }))}
    >
      <Import size={15} strokeWidth={1.75} />{t(lang, "putBack")}
    </button>
    <button class="btn" onclick={add} {@attach fromAction(tip, () => ({ note: t(lang, "addKeyHint") }))}>
      <ListPlus size={15} strokeWidth={1.75} />{t(lang, "addKey")}
    </button>
    <input
      class="field num"
      inputmode="decimal"
      value={(typed ?? next).toFixed(2)}
      aria-label={t(lang, "addAt")}
      aria-describedby={why("add") ? "add-time-why" : undefined}
      onchange={(e) => {
        const at = seconds(e.currentTarget.value);
        typed = Number.isFinite(at) ? keyTime(at) : null;
        judge("add", at, typed ?? undefined);
        e.currentTarget.value = (typed ?? next).toFixed(2);
      }}
      {@attach fromAction(tip, () => t(lang, "addAt"))}
    />
    <span class="unit">{t(lang, "seconds")}</span>
  </div>
  {#if why("add")}
    <p class="hint file-problem" id="add-time-why">{why("add")}</p>
  {/if}

  <label class="switch-row">
    {t(lang, "loops")}
    <input
      class="switch"
      type="checkbox"
      checked={!!making.clip.loop}
      onchange={(e) => viewer.maker.setClipLoop(e.currentTarget.checked)}
    />
  </label>
  <div class="setting-row">
    <span>{t(lang, "equipment")}</span>
    <label class={["select", { on: !!making.clip.setup }]}>
      <select
        aria-label={t(lang, "equipment")}
        value={making.clip.setup ?? ""}
        onchange={(e) => viewer.maker.setClipSetup(e.currentTarget.value || null)}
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

  {#if viewer.maker.madeProblem}
    <p class="hint file-problem">{t(lang, "cannotPlay", { reason: viewer.maker.madeProblem })}</p>
  {:else if keys.length < 2}
    <p class="hint">{t(lang, "needKeys")}</p>
  {/if}
  <p class="hint">{t(lang, "makeHint")}</p>
</section>
