<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import X from "@lucide/svelte/icons/x";
  import { formatState, summarize } from "../debug";
  import { clipName, layerName, poseName, t } from "../i18n";
  import { BACKGROUND_TEXT, CENTRE_TEXT, FLOOR_TEXT, THEME_TEXT } from "../look";
  import { chipLabels, groupViews, shownOn } from "../selection";
  import type { Viewer } from "../state.svelte";
  import CopyButton from "./CopyButton.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const views = $derived(
    groupViews(viewer.figure.meta, shownOn(viewer.figure.meta, viewer.figure.shown, viewer.figure.head)),
  );
  const names = $derived(new Map(viewer.figure.meta.structures.map((s) => [s.id, s.names[lang] ?? s.names.en])));

  // Live: the state as it is after every frame drawn. The text below is exactly what the button copies.
  const snapshot = $derived.by(() => {
    void viewer.drawn;
    return viewer.state();
  });
  const text = $derived(formatState(snapshot));
  const facts = $derived(summarize(snapshot));

  const SHOWN = 4; // names listed before "and n more"
  const highlight = $derived(chipLabels(viewer.figure.meta, views, viewer.highlight, lang).map((c) => c.name));
  const camera = $derived(
    t(lang, "cameraAt", {
      type: t(lang, snapshot.camera.type),
      azimuth: Math.round(facts.camera.azimuth),
      elevation: Math.round(facts.camera.elevation),
      distance: facts.camera.distance.toFixed(2),
    }),
  );

  let failed = $state(false);
  let pre: HTMLElement | undefined = $state();

  function done(ok: boolean) {
    failed = !ok;
    if (!ok && pre) getSelection()?.selectAllChildren(pre); // ready for copying by hand
  }
</script>

<div class="scroll debug">
  <p class="hint">{t(lang, "debugIntro")}</p>
  <CopyButton {lang} primary label={t(lang, "copyState")} text={() => text} ondone={done} />
  {#if failed}
    <p class="hint">{t(lang, "copyFailed")}</p>
  {/if}

  <dl class="facts">
    <dt>{t(lang, "stateModel")}</dt>
    <dd>
      {snapshot.model.name}
      {snapshot.model.version}, {t(
        lang,
        snapshot.compare ? "modelCompare" : snapshot.variant === "lite" ? "modelLite" : "modelFull",
      )}<small>
        {snapshot.model.file}
      </small>
    </dd>
    <dt>{t(lang, "stateMode")}</dt>
    <dd>
      {t(lang, snapshot.mode)}{#if snapshot.mode === "xray"}, {t(lang, "opacity").toLowerCase()}
        {Math.round(snapshot.opacity * 100)} %{/if}
    </dd>
    {#if snapshot.theme && snapshot.scene}
      <dt>{t(lang, "scene")}</dt>
      <dd>
        {t(lang, THEME_TEXT[snapshot.theme])}
        <small>
          {t(lang, "floor")}: {t(lang, FLOOR_TEXT[snapshot.scene.floor])}, {t(lang, "background")}:
          {t(lang, BACKGROUND_TEXT[snapshot.scene.background])}, {t(lang, "centre")}:
          {t(lang, CENTRE_TEXT[snapshot.scene.centre])}
        </small>
      </dd>
    {/if}
    <dt>{t(lang, "layers")}</dt>
    <dd>
      {facts.hiddenLayers.length
        ? t(lang, "hiddenLayers", { list: facts.hiddenLayers.map((id) => layerName(lang, id)).join(", ") })
        : t(lang, "allShown")}
    </dd>
    <dt>{t(lang, "highlighted")}</dt>
    <dd>
      {#if highlight.length}
        {highlight.slice(0, SHOWN).join(", ")}
        {#if highlight.length > SHOWN}{t(lang, "andMore", { n: highlight.length - SHOWN })}{/if}
      {:else}
        {t(lang, "nothing")}
      {/if}
    </dd>
    {#if snapshot.use}
      <dt>{t(lang, "inUse")}</dt>
      <dd>
        {#if viewer.figure.worksOut}
          {t(lang, "workedOut")}
          <button class="link" onclick={() => viewer.setUseGiven(true)}>{t(lang, "showGiven")}</button>
        {:else}
          {viewer.figure.use
            ? t(lang, "structures", {
                n: Object.values(viewer.figure.use).reduce((n, ids) => n + Object.keys(ids).length, 0),
              })
            : t(lang, "noUseShort")}, {t(lang, "asGiven")}
          {#if viewer.useGiven}
            <button class="link" onclick={() => viewer.setUseGiven(false)}>{t(lang, "showWorkedOut")}</button>
          {/if}
        {/if}
      </dd>
    {/if}
    {#if snapshot.stretched}
      <dt>{t(lang, "stretched")}</dt>
      <dd>{t(lang, "structures", { n: viewer.figure.stretched.size })}</dd>
    {/if}
    {#if snapshot.file}
      <dt>{t(lang, "stateFile")}</dt>
      <dd>
        {snapshot.file.name}<small>
          {t(lang, "fileCounts", {
            poses: Object.keys(snapshot.file.motion.poses ?? {}).length,
            clips: Object.keys(snapshot.file.motion.clips ?? {}).length,
          })}
        </small>
      </dd>
    {/if}
    {#if snapshot.making}
      <dt>{t(lang, "stateMaking")}</dt>
      <dd>
        {snapshot.making.name}<small>
          {t(lang, "makingCounts", {
            keys: snapshot.making.clip.keys.length,
            key: snapshot.making.key === null ? "–" : snapshot.making.key + 1,
          })}
        </small>
      </dd>
    {/if}
    <dt>{t(lang, "stateFigure")}</dt>
    <dd>
      {#if snapshot.clip}
        {t(lang, "showsClip", { name: clipName(lang, snapshot.clip.name), time: snapshot.clip.time.toFixed(2) })}
      {:else if snapshot.pose}
        {t(lang, "showsPose", { name: poseName(lang, snapshot.pose) })}
      {:else}
        {t(lang, "custom")}
      {/if}
      {#if snapshot.otherSide}<small>{t(lang, "otherSide")}</small>{/if}
    </dd>
    {#if facts.shows === "own"}
      <dt>{t(lang, "stateAngles")}</dt>
      <dd>
        {#each facts.angles as a (a.joint)}
          <span class="angle"><code>{a.joint}</code> {a.values}</span>
        {:else}
          {t(lang, "noAngles")}
        {/each}
      </dd>
    {/if}
    <dt>{t(lang, "stateCamera")}</dt>
    <dd>{camera}</dd>
    <dt>{t(lang, "stateCanvas")}</dt>
    <dd class="num">{snapshot.viewport[0]} × {snapshot.viewport[1]} px</dd>
  </dl>

  <section>
    <h2>{t(lang, "marks")}</h2>
    <label class="switch-row">
      {t(lang, "markPoints")}
      <input class="switch" type="checkbox" bind:checked={viewer.marking} />
    </label>
    {#if viewer.marking || !viewer.marks.length}
      <p class="hint">{t(lang, viewer.marking ? "markHint" : "noMarks")}</p>
    {/if}
    {#if viewer.marks.length}
      <ol class="marks">
        {#each viewer.marks as mark, i (i)}
          <li>
            <span class="index num">{i + 1}</span>
            {names.get(mark.structure) ?? mark.structure}
            <button
              class="icon-btn"
              aria-label={t(lang, "remove")}
              onclick={() => viewer.removeMark(i)}
              {@attach fromAction(tip, () => t(lang, "remove"))}
            >
              <X size={14} />
            </button>
          </li>
        {/each}
      </ol>
      <button class="link" onclick={() => viewer.clearMarks()}>{t(lang, "clearMarks")}</button>
    {/if}
  </section>

  <section>
    <div class="text-head">
      <h2>{t(lang, "stateText")}</h2>
      <span class="hint num">{t(lang, "lines", { n: text.split("\n").length })}</span>
    </div>
    <pre class="code" bind:this={pre}>{text}</pre>
  </section>
</div>
