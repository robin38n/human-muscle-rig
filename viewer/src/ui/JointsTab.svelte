<script lang="ts" module>
  import { fromAction } from "svelte/attachments";
  // which groups of the joint panel are open: kept for every joint, and over a visit to another tab
  const open = $state({ rotations: true, position: true, holds: false });
</script>

<script lang="ts">
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import ChevronRight from "@lucide/svelte/icons/chevron-right";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import Save from "@lucide/svelte/icons/save";
  import Undo2 from "@lucide/svelte/icons/undo-2";
  import X from "@lucide/svelte/icons/x";
  import type { Handle } from "../engine/solver";
  import { clipName, partName, poseName, startName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import CopyButton from "./CopyButton.svelte";
  import { download } from "./download";
  import { say } from "./shared.svelte";
  import JointGlyph from "./JointGlyph.svelte";
  import JointHolds from "./JointHolds.svelte";
  import JointPosition from "./JointPosition.svelte";
  import JointSliders from "./JointSliders.svelte";
  import OpenFile from "./OpenFile.svelte";
  import Outside from "./Outside.svelte";
  import { STARTS, handleColor, isPivot, jointRows } from "./joints";
  import { ordered } from "./lists";
  import { phone } from "./phone.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const rows = $derived(jointRows(viewer.handles));
  const handle = $derived(viewer.handles.find((h) => h.id === viewer.handle));
  let fallback = $state("");

  const toggle = (h: Handle) => (viewer.handle = viewer.handle === h.id ? null : h.id);

  // where the own pose starts: the starting points, then every pose under where it comes from (the open file, each
  // file of the library, the examples)
  const starts = $derived(STARTS.filter((name) => viewer.figure.poses[name]));
  const origins = $derived(viewer.figure.motion.origins.filter((o) => o.poses.length));
  const from = $derived(viewer.figure.useFrom);
  const started = $derived(
    from?.kind === "pose"
      ? startName(lang, from.name)
      : from
        ? t(lang, "startFrame", { name: clipName(lang, from.name) })
        : t(lang, "startNone"),
  );

  let problem = $state(""); // why the last file chosen could not be opened, or the last start placed

  // a pose to start from, by key: one of the library or the open file that cannot be placed says why
  function start(key: string) {
    viewer.startFrom(key);
    const why = viewer.figure.failed.poses[key];
    problem = why ? t(lang, "cannotPlace", { name: poseName(lang, key), reason: why }) : "";
  }
  function save() {
    const { name, text } = viewer.figure.motion.saveFile();
    download(name, text);
    say(t(lang, "saySaved", { name }));
  }

  // A joint moved on the figure is about where it goes, so its position comes into view; another joint
  // starts at the top of its panel.
  let inspector: HTMLElement | undefined = $state();
  let position: HTMLElement | undefined = $state();
  let shown: string | null = null;
  let scrolled = $state(false);
  $effect(() => {
    const id = viewer.handle;
    if (viewer.dragging) position?.scrollIntoView({ block: "nearest" });
    else if (id !== shown && inspector) inspector.scrollTop = 0;
    shown = id;
  });
</script>

<!-- a phone shows the list or the chosen joint -->
<div class="scroll fit" hidden={phone.on && handle !== undefined}>
  <!-- where the pose comes from and goes to: a pose to start from, the motion file -->
  <section class="source">
    <div class="setting-row">
      <span>{t(lang, "startFrom")}</span>
      <label class="select" {@attach fromAction(tip, () => ({ note: t(lang, "startFromHint") }))}>
        <select
          aria-label={t(lang, "startFrom")}
          value={from?.kind === "pose" ? from.name : ""}
          onchange={(e) => start(e.currentTarget.value)}
        >
          <option value="" disabled hidden>{t(lang, "startNone")}</option>
          <optgroup label={t(lang, "starts")}>
            {#each starts as name (name)}
              <option value={name}>{startName(lang, name)}</option>
            {/each}
          </optgroup>
          {#each origins as origin (origin.id)}
            <optgroup label={origin.id === "examples" ? t(lang, "examples") : origin.name}>
              {#each ordered(origin, "poses", (key) => poseName(lang, key)) as key (key)}
                <option value={key}>{poseName(lang, key)}</option>
              {/each}
            </optgroup>
          {/each}
        </select>
        <span class="shown">{started}</span>
        <ChevronDown size={12} />
      </label>
    </div>
    {#if problem}
      <p class="hint file-problem">{problem}</p>
    {/if}
    {#if viewer.figure.opened}
      <div class="list-head">
        <span class="file-name">{viewer.figure.opened.name}</span>
        <button
          class="icon-btn"
          aria-label={t(lang, "closeFile")}
          onclick={() => viewer.figure.motion.closeFile()}
          {@attach fromAction(tip, () => t(lang, "closeFile"))}
        >
          <X size={14} />
        </button>
      </div>
    {/if}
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
  </section>
  <p class="hint">{t(lang, "editHint")}</p>
  <!-- beside the chosen joint's sliders, else here -->
  {#if !handle}<Outside {viewer} />{/if}
  {#if viewer.figure.own.holds}
    <div class="held">
      <p class="hint">{t(lang, "holdsNote")}</p>
      <button
        class="btn"
        onclick={() => viewer.leap(() => viewer.figure.own.letGo())}
        {@attach fromAction(tip, () => ({ note: t(lang, "letGoHint") }))}
      >
        {t(lang, "letGo")}
      </button>
    </div>
  {/if}

  <!-- the legend of the handle colours, and the way to a joint without aiming at its handle -->
  <ul class="legend">
    {#each rows as row (row.part)}
      {const sides = $derived([row.right, row.left].filter((h) => h !== undefined))}
      <li class={{ on: [row.mid, ...sides].some((h) => h?.id === viewer.handle) }}>
        {#if row.mid}
          {const h = $derived(row.mid)}
          <button class="row-main" aria-pressed={viewer.handle === h.id} onclick={() => toggle(h)}>
            <JointGlyph color={row.color} pivot={row.pivot} />
            {partName(lang, row.part)}
          </button>
        {:else}
          <!-- the name takes the right side first, then the other one -->
          <button
            class="row-main"
            tabindex="-1"
            onclick={() => (viewer.handle = (sides.find((h) => h.id !== viewer.handle) ?? sides[0]).id)}
          >
            <JointGlyph color={row.color} pivot={row.pivot} />
            {partName(lang, row.part)}
          </button>
          {#each sides as h (h.id)}
            {const letter = $derived(h.side === "r" ? "R" : "L")}
            <button
              class="side"
              aria-pressed={viewer.handle === h.id}
              aria-label="{letter}, {partName(lang, h.part, h.side)}"
              onclick={() => toggle(h)}
            >
              {letter}
            </button>
          {/each}
        {/if}
      </li>
    {/each}
  </ul>
  <p class="hint">{t(lang, "pivotNote")}</p>

  <button class="section-head holds-head" aria-expanded={open.holds} onclick={() => (open.holds = !open.holds)}>
    <span class="twirl"><ChevronRight size={14} /></span>
    {t(lang, "holdsGroup")}
    {#if viewer.figure.own.holds}<span class="count num">{viewer.figure.own.holds.length}</span>{/if}
  </button>
  {#if open.holds}
    <JointHolds {viewer} />
  {/if}

  {#if fallback}
    <p class="hint">{t(lang, "copyFailed")}</p>
    <textarea class="code" readonly rows="8">{fallback}</textarea>
  {/if}
</div>
<!-- below the list and always in view, so the sliders are at hand whichever joint is picked -->
<section class="inspector" bind:this={inspector} onscroll={(e) => (scrolled = e.currentTarget.scrollTop > 0)}>
  {#if handle}
    <header class={{ over: scrolled }}>
      <JointGlyph color={handleColor(handle.part)} pivot={isPivot(handle)} />
      <h2>{partName(lang, handle.part, handle.side)}</h2>
      <button
        class="icon-btn"
        aria-label={t(lang, "deselect")}
        onclick={() => (viewer.handle = null)}
        {@attach fromAction(tip, () => t(lang, "deselect"))}
      >
        <X size={16} strokeWidth={1.75} />
      </button>
    </header>
    <Outside {viewer} />
    <button class="section-head" aria-expanded={open.rotations} onclick={() => (open.rotations = !open.rotations)}>
      <span class="twirl"><ChevronRight size={14} /></span>
      {t(lang, "rotations")}
    </button>
    {#if open.rotations}
      <JointSliders {viewer} {handle} />
    {/if}
    <div bind:this={position}>
      <button class="section-head" aria-expanded={open.position} onclick={() => (open.position = !open.position)}>
        <span class="twirl"><ChevronRight size={14} /></span>
        {t(lang, "position")}
      </button>
      {#if open.position}
        <JointPosition {viewer} {handle} />
      {/if}
    </div>
  {:else if !phone.on}
    <p class="hint"><strong>{t(lang, "noJoint")}</strong> {t(lang, "noJointHint")}</p>
  {/if}
</section>
<div class="tab-foot">
  <button
    class="btn"
    disabled={!viewer.figure.own.edited}
    onclick={() => viewer.leap(() => viewer.figure.own.reset())}
    {@attach fromAction(tip, () => ({ note: t(lang, "resetPoseHint") }))}
  >
    <RotateCcw size={15} strokeWidth={1.75} />{t(lang, "resetPose")}
  </button>
  {#if phone.on}
    <button class="btn" onclick={() => !viewer.undo() && say(t(lang, "sayNoUndo"))}>
      <Undo2 size={15} strokeWidth={1.75} />{t(lang, "undo")}
    </button>
  {:else}
    <CopyButton
      {lang}
      label={t(lang, "copyAngles")}
      hint={t(lang, "copyAnglesHint")}
      text={() => viewer.figure.poseText()}
      ondone={(ok, text) => (fallback = ok ? "" : text)}
    />
  {/if}
</div>
