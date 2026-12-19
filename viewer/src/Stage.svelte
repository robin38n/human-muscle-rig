<script lang="ts">
  import Info from "@lucide/svelte/icons/info";
  import Maximize from "@lucide/svelte/icons/maximize";
  import Minimize from "@lucide/svelte/icons/minimize";
  import { untrack } from "svelte";
  import { t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import { Fold } from "./ui/fold";
  import { FullScreen } from "./ui/fullscreen";
  import KeysHint from "./ui/KeysHint.svelte";
  import Legend from "./ui/Legend.svelte";
  import LoadBar from "./ui/LoadBar.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import { about, railShown, rememberRail } from "./ui/shared.svelte";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";

  // What is drawn over the figure, in the page's main landmark beside the canvas (index.html): the rail of tools at the
  // top left, the note that Isolate shows nothing yet, the foot, and the button for full screen in the bottom right
  // corner, with the way to the model's credit above it in full screen, where the panel and its credit are gone.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  let rail = $state(0); // how wide the rail is
  let stage: HTMLElement | undefined = $state();
  // the rail: unfolded at the first visit and as the window left it, folded at each entry into full screen (ui/fold.ts)
  const fold = new Fold(railShown(), rememberRail);
  let open = $state(fold.open);
  // Escape hides the labels beside the rail and the corner until the pointer moves onto something or focus moves (WCAG
  // 1.4.13)
  let quiet = $state(false);

  // Full screen: the browser's for <main>, else the window filled (ui/fullscreen.ts); the panel goes either way
  // (html.full in app.css). Said in the stage's live region.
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
  const fullLabel = $derived(t(lang, full ? "fullScreenExit" : "fullScreen"));

  $effect(() => {
    const node = stage;
    if (!node) return;
    const changed = () => screen.changed();
    const wake = () => (quiet = false);
    // Escape leaves the window's full screen once no flyout or dialog takes it (the browser's own leaves its own)
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      quiet = true;
      if (e.defaultPrevented || screen.way !== "window") return;
      if (document.querySelector("dialog[open]") || node.querySelector(".popover")) return;
      void screen.leave();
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
  <div class="stage" class:quiet bind:this={stage}>
    <h1 class="sr-only">{t(lang, "pageTitle", { name: viewer.figure.meta.name })}</h1>
    <Overlay {viewer} clear={12 + rail} />
    <!-- what the figure is doing, at the top in the middle, in sight with the rail folded too -->
    {#if viewer.mode === "isolate" && !viewer.highlight.size}
      <div class="stage-note"><p class="float">{t(lang, "isolateEmpty")}</p></div>
    {/if}
    <Toolbar
      {viewer}
      {open}
      onfold={() => {
        fold.toggle();
        open = fold.open;
      }}
      bind:width={rail}
    />
    <div class="stage-foot">
      <KeysHint {viewer} />
      <Legend {viewer} />
      <LoadBar {viewer} />
      {#if viewer.figure.clip}
        <Transport {viewer} />
      {/if}
    </div>
    <div class="corner float">
      {#if full}
        <div class="rail-item">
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
      <div class="rail-item">
        <button class="rail-button" aria-label={fullLabel} onclick={() => screen.toggle()}>
          {#if full}
            <Minimize size={16} strokeWidth={1.75} />
          {:else}
            <Maximize size={16} strokeWidth={1.75} />
          {/if}
        </button>
        <span class="rail-label" aria-hidden="true">{fullLabel}</span>
      </div>
    </div>
  </div>
{/if}
