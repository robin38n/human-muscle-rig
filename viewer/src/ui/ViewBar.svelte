<script lang="ts">
  import ArrowLeft from "@lucide/svelte/icons/arrow-left";
  import Ellipsis from "@lucide/svelte/icons/ellipsis";
  import Maximize from "@lucide/svelte/icons/maximize";
  import Minimize from "@lucide/svelte/icons/minimize";
  import Minus from "@lucide/svelte/icons/minus";
  import Plus from "@lucide/svelte/icons/plus";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import ScanSearch from "@lucide/svelte/icons/scan-search";
  import { CAMERA_KEYS, ariaKeys, keyText } from "../engine/navigate";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { holdable } from "./holdable";
  import RailMenu from "./RailMenu.svelte";
  import { roving } from "./roving";
  import { onMac } from "./stagekeys";
  import ViewSteps from "./ViewSteps.svelte";

  // How the figure is looked at, in the stage's bottom right corner, where map programs have it: from the foot up full
  // screen, the menu with every step and view, farther and closer (held, they move on), what fits the picture, the way
  // back to the start and, once the view was moved, to the one before, which moves no other button as it comes. A toolbar
  // of one stop of Tab, as the rail on the left.
  let { viewer, full, onfull }: { viewer: Viewer; full: boolean; onfull: () => void } = $props();
  const lang = $derived(viewer.lang);
  const mac = onMac();
  const row = (id: string) => CAMERA_KEYS.find((k) => k.id === id)!;
  const fullLabel = $derived(t(lang, full ? "fullScreenExit" : "fullScreen"));
  const held = holdable((action, step) => viewer.navigate(action, true, step));

  // the way back goes with focus in it, once there is none any more: focus moves to the button under it
  $effect.pre(() => {
    const gone = !viewer.goesBack && document.activeElement?.closest(".view-tools > .previous");
    if (gone) gone.nextElementSibling?.querySelector<HTMLElement>(".rail-button")?.focus();
  });
</script>

{#snippet button(id: string, Icon: typeof Plus, note = "")}
  {@const k = row(id)}
  {@const name = t(lang, "withKey", { label: t(lang, k.label), key: keyText(k.keys[0], mac) })}
  <div class="rail-item {id}">
    <button
      class="rail-button"
      aria-label={t(lang, k.label)}
      aria-describedby={note ? `${id}-note` : undefined}
      aria-keyshortcuts={ariaKeys(k.keys)}
      use:held={k.action}
    >
      <Icon size={16} strokeWidth={1.75} />
    </button>
    <span class="rail-label" aria-hidden="true">
      {name}{#if note}<small id="{id}-note">{note}</small>{/if}
    </span>
  </div>
{/snippet}

<div class="view-tools float" role="toolbar" aria-orientation="vertical" aria-label={t(lang, "viewMenu")} use:roving>
  {#if viewer.goesBack}{@render button("previous", ArrowLeft)}{/if}
  {@render button("reset", RotateCcw)}
  {@render button("frame", ScanSearch, t(lang, "fitNote"))}
  <div class="rail-rule"></div>
  {@render button("zoom-in", Plus)}
  {@render button("zoom-out", Minus)}
  <div class="rail-rule"></div>
  <RailMenu id="view-menu" kind="view-menu" name={t(lang, "viewMenu")} note={t(lang, "viewMenuNote")}>
    {#snippet icon()}
      <Ellipsis size={16} strokeWidth={1.75} />
    {/snippet}
    <ViewSteps {viewer} />
  </RailMenu>
  <div class="rail-item full-screen">
    <button class="rail-button" aria-label={fullLabel} onclick={onfull}>
      {#if full}
        <Minimize size={16} strokeWidth={1.75} />
      {:else}
        <Maximize size={16} strokeWidth={1.75} />
      {/if}
    </button>
    <span class="rail-label" aria-hidden="true">{fullLabel}</span>
  </div>
</div>
