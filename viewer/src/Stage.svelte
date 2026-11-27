<script lang="ts">
  import { t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import KeysHint from "./ui/KeysHint.svelte";
  import Legend from "./ui/Legend.svelte";
  import LoadBar from "./ui/LoadBar.svelte";
  import Overlay from "./ui/Overlay.svelte";
  import { Reveal } from "./ui/reveal";
  import Toolbar from "./ui/Toolbar.svelte";
  import Transport from "./ui/Transport.svelte";

  // What is drawn over the figure, in the page's main landmark beside the canvas (index.html).
  let { viewer }: { viewer: Viewer } = $props();
  let bar = $state(0); // height of the toolbar
  let toolbar: HTMLElement | undefined = $state();
  let shown = $state(true);

  // The bar is in sight while the pointer moves over the stage and a while after, while it is pointed at, used from
  // the keyboard or a menu of it is open; Escape takes it away (ui/reveal.ts). A page driven by a tool (webdriver)
  // keeps it, so that the shots of the interface show it.
  $effect(() => {
    const node = toolbar;
    shown = true;
    if (!node || navigator.webdriver) return;
    const reveal = new Reveal((on) => (shown = on));
    const stage = viewer.canvas.parentElement!;
    const skip = document.getElementById("skip");
    // focus from the keyboard holds the bar; a click that leaves a button focused does not
    const keyboard = (e: Event) => e.target instanceof Element && e.target.matches(":focus-visible");
    const ours = (target: EventTarget | null) =>
      target instanceof Node && (node.contains(target) || !!skip?.contains(target));
    const listen: [EventTarget, string, (e: Event) => void][] = [
      [stage, "pointermove", () => reveal.moved()],
      [node, "pointerenter", () => reveal.over(true)],
      [node, "pointerleave", () => reveal.over(false)],
      [node, "focusin", (e) => reveal.focus(keyboard(e))],
      [node, "focusout", (e) => !ours((e as FocusEvent).relatedTarget) && reveal.focus(false)],
      ...(skip
        ? ([
            [skip, "focusin", (e) => reveal.focus(keyboard(e))],
            [skip, "focusout", (e) => !ours((e as FocusEvent).relatedTarget) && reveal.focus(false)],
          ] as [EventTarget, string, (e: Event) => void][])
        : []),
      [
        window,
        "keydown",
        (e) => {
          const key = e as KeyboardEvent;
          if (key.key === "Escape" && !key.defaultPrevented && !document.querySelector("dialog[open]"))
            reveal.dismiss();
        },
      ],
    ];
    for (const [target, type, run] of listen) target.addEventListener(type, run);
    // a menu of the bar is open: its button says so
    const menus = new MutationObserver(() => reveal.menu(!!node.querySelector('[aria-expanded="true"]')));
    menus.observe(node, { subtree: true, attributes: true, attributeFilter: ["aria-expanded"] });
    return () => {
      reveal.stop();
      menus.disconnect();
      for (const [target, type, run] of listen) target.removeEventListener(type, run);
    };
  });
</script>

{#if viewer.uiVisible}
  <div class="stage">
    <h1 class="sr-only">{t(viewer.lang, "pageTitle", { name: viewer.meta.name })}</h1>
    <Overlay {viewer} below={bar + 12} />
    <Toolbar {viewer} idle={!shown} bind:height={bar} bind:node={toolbar} />
    <div class="stage-foot">
      <KeysHint {viewer} />
      <Legend {viewer} />
      <LoadBar {viewer} />
      {#if viewer.clip}
        <Transport {viewer} />
      {/if}
    </div>
  </div>
{/if}
