<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import ArrowLeft from "@lucide/svelte/icons/arrow-left";
  import Info from "@lucide/svelte/icons/info";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import { untrack } from "svelte";
  import { type Key, clipName, poseName, t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import Away from "./ui/Away.svelte";
  import { figureKeys } from "./ui/figurekeys";
  import { Fold } from "./ui/fold";
  import { FullScreen } from "./ui/fullscreen";
  import Highlighted from "./ui/Highlighted.svelte";
  import KeysHint from "./ui/KeysHint.svelte";
  import Legend from "./ui/Legend.svelte";
  import LoadBar from "./ui/LoadBar.svelte";
  import Named from "./ui/Named.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import { phone } from "./ui/phone.svelte";
  import { about, railShown, rememberRail } from "./ui/shared.svelte";
  import StageMenu from "./ui/StageMenu.svelte";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";
  import ViewAxes from "./ui/ViewAxes.svelte";
  import ViewBar from "./ui/ViewBar.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  let rail = $state(0);
  let note = $state(0);
  let stage: HTMLElement | undefined = $state();
  const fold = new Fold(railShown(), rememberRail);
  let open = $state(fold.open);
  let quiet = $state(false);

  let full = $state(false);
  const screen = new FullScreen(
    untrack(() => viewer.canvas.parentElement!),
    (on) => {
      full = on;
      fold.fullScreen(on);
      open = fold.open;
      document.documentElement.classList.toggle("full", on);
      const status = document.getElementById("stage-status");
      if (!status) return;
      status.textContent = "";
      setTimeout(() => (status.textContent = t(viewer.lang, on ? "sayFullScreen" : "sayFullScreenLeft")), 100);
    },
  );

  $effect(() => {
    const [x, y] = phone.on ? [16, phone.open ? 14 : 56] : [64, 60];
    untrack(() => viewer.setMargins(x, y));
  });
  $effect(() => {
    const { classList } = document.documentElement;
    classList.toggle("player", phone.on && viewer.figure.clip !== null);
    classList.toggle("picks", phone.on && phone.open && (viewer.tab === "anatomy" || viewer.highlight.size > 0));
  });

  $effect.pre(() => {
    const gone = !viewer.goesBack && document.activeElement?.closest(".previous");
    const next = gone && gone.nextElementSibling;
    if (next) (next.querySelector<HTMLElement>(".rail-button") ?? (next as HTMLElement)).focus();
  });

  const what = $derived(
    viewer.figure.clip
      ? clipName(lang, viewer.figure.clip)
      : viewer.figure.pose
        ? poseName(lang, viewer.figure.pose)
        : viewer.figure.own.angles
          ? t(lang, "custom")
          : poseName(lang, "rest"),
  );
  const shown = $derived(viewer.otherSide ? t(lang, "onOtherSide", { name: what }) : what);
  $effect(() => {
    viewer.canvas.setAttribute("aria-label", t(lang, "stageLabel", { name: shown }));
    viewer.canvas.setAttribute("aria-roledescription", t(lang, "stageRole"));
    const help = document.getElementById("stage-help");
    if (help) help.textContent = t(lang, phone.on ? "touchHint" : "stageHelp");
  });
  const before = untrack(() => viewer.viewNote?.n);
  $effect(() => {
    const note = viewer.viewNote;
    const status = document.getElementById("stage-status");
    if (!note || note.n === before || !status) return;
    const text = untrack(() => {
      const word = (k?: Key) => (k ? t(viewer.lang, k) : "");
      return t(viewer.lang, note.text, { side: word(note.side), height: word(note.height) });
    });
    status.textContent = "";
    const timer = setTimeout(() => (status.textContent = text), 400);
    return () => clearTimeout(timer);
  });

  $effect(() => {
    const node = stage;
    if (!node) return;
    const changed = () => screen.changed();
    const wake = () => (quiet = false);
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || e.repeat) return;
      quiet = true;
      if (e.defaultPrevented || document.querySelector("dialog[open], .popover, .stage-menu")) return;
      if (screen.way === "window") void screen.leave();
      else if (viewer.mode === "isolate" || node.parentElement!.contains(e.target as Node)) {
        if (viewer.stepBack()) e.preventDefault();
      }
    };
    const listen: [EventTarget, string, EventListener][] = [
      [document, "fullscreenchange", changed],
      [window, "keydown", key as EventListener],
      [node, "pointerover", wake],
      [node, "focusin", wake],
    ];
    for (const [target, type, run] of listen) target.addEventListener(type, run);
    return () => {
      for (const [target, type, run] of listen) target.removeEventListener(type, run);
    };
  });
</script>

{#if viewer.uiVisible}
  <div class={["stage", { quiet }]} bind:this={stage} {@attach fromAction(figureKeys, () => viewer.canvas)}>
    <h1 class="sr-only">{t(lang, "pageTitle", { name: viewer.figure.meta.name })}</h1>
    <Overlay {viewer} clear={12 + rail} below={note} />
    <Away {viewer} listed={viewer.tab === "anatomy" && !phone.on && !full} bind:height={note} />
    {#if phone.on}
      <button class="about-model" aria-haspopup="dialog" onclick={() => (about.open = true)}>
        <span class="product">
          {viewer.figure.meta.name} <span class="version">{viewer.figure.meta.version}</span>
        </span>
        <Info size={16} strokeWidth={1.75} />
      </button>
      {#if viewer.goesBack}
        <button
          class="previous float"
          aria-label={t(lang, "previousView")}
          onclick={() => viewer.navigate({ kind: "previous" })}
        >
          <ArrowLeft size={20} strokeWidth={1.75} />
        </button>
      {/if}
      <button class="reset float" aria-label={t(lang, "resetView")} onclick={() => viewer.navigate({ kind: "reset" })}>
        <RotateCcw size={20} strokeWidth={1.75} />
      </button>
      {#if !phone.open}<ViewAxes {viewer} />{/if}
    {:else}
      <Toolbar
        {viewer}
        {open}
        onfold={() => {
          fold.toggle();
          open = fold.open;
        }}
        bind:width={rail}
      />
      <ViewAxes {viewer} />
      <ViewBar {viewer} {full} onfull={() => screen.toggle()} />
    {/if}
    <div class="stage-foot">
      <KeysHint {viewer} />
      <Legend {viewer} />
      <LoadBar {viewer} />
      {#if phone.on}
        <Highlighted {viewer} line />
      {/if}
      {#if viewer.figure.clip}
        <Transport {viewer} />
      {/if}
    </div>
    {#if full}
      <div class="corner rail-item float">
        <button
          class="rail-button"
          aria-label={t(lang, "about")}
          aria-haspopup="dialog"
          onclick={() => (about.open = true)}
        >
          <Info size={16} strokeWidth={1.75} />
        </button>
        <span class="rail-label" aria-hidden="true">{t(lang, "about")}</span>
      </div>
    {/if}
    <Named {viewer} />
    <StageMenu {viewer} />
  </div>
{/if}
