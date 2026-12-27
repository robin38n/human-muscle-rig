<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import BicepsFlexed from "@lucide/svelte/icons/biceps-flexed";
  import Bug from "@lucide/svelte/icons/bug";
  import CirclePlay from "@lucide/svelte/icons/circle-play";
  import Keyboard from "@lucide/svelte/icons/keyboard";
  import SlidersHorizontal from "@lucide/svelte/icons/sliders-horizontal";
  import SquareUserRound from "@lucide/svelte/icons/square-user-round";
  import Waypoints from "@lucide/svelte/icons/waypoints";
  import { t } from "../i18n";
  import { TABS, type Tab, type Viewer } from "../state.svelte";
  import AnatomyTab from "./AnatomyTab.svelte";
  import DebugTab from "./DebugTab.svelte";
  import { buttonKeys } from "./figurekeys";
  import JointsTab from "./JointsTab.svelte";
  import LangChoice from "./LangChoice.svelte";
  import MovesTab from "./MovesTab.svelte";
  import { phone, sized } from "./phone.svelte";
  import PosesTab from "./PosesTab.svelte";
  import { about, help } from "./shared.svelte";
  import ThemeSwitch from "./ThemeSwitch.svelte";
  import { tip } from "./tip";
  import ViewTab from "./ViewTab.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const ICONS = {
    anatomy: BicepsFlexed,
    poses: SquareUserRound,
    joints: Waypoints,
    moves: CirclePlay,
    debug: Bug,
    view: SlidersHorizontal,
  };
  const lang = $derived(viewer.lang);
  // a phone has its tools in a tab, and leaves reporting a flaw to a larger screen
  const tabs = $derived(TABS.filter((tab) => tab !== (phone.on ? "debug" : "view")));
  $effect(() => {
    if (!tabs.includes(viewer.tab)) viewer.setTab("anatomy");
  });

  // On a phone a tab opens its sheet and, pressed again, folds it away; the grabber at the sheet's head makes it taller
  // or lower. A tall sheet makes room for the figure once something was chosen from it.
  function choose(tab: Tab) {
    phone.open = tab !== viewer.tab || !phone.open;
    viewer.setTab(tab);
  }
  function grab(dy?: number) {
    Object.assign(phone, sized(phone, dy));
    if (!phone.open) document.getElementById(`tab-${viewer.tab}`)?.focus();
  }
  let from = 0; // where a finger took the grabber
  $effect(() => {
    void [viewer.tab, viewer.highlight, viewer.figure.pose, viewer.figure.clip];
    phone.tall = false;
  });
  $effect(() => {
    const { classList } = document.documentElement;
    classList.toggle("sheet", phone.on && phone.open);
    classList.toggle("tall", phone.on && phone.open && phone.tall);
  });

  // The arrow keys, Home and End move focus from tab to tab; Enter or Space opens the one focused, as entering Joints
  // takes the pose over.
  function arrows(e: KeyboardEvent, tab: Tab) {
    const at = tabs.indexOf(tab);
    const keys: Record<string, number> = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: tabs.length - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    document.getElementById(`tab-${tabs[(keys[e.key] + tabs.length) % tabs.length]}`)?.focus();
  }
  const helpLabel = $derived(t(lang, "withKey", { label: t(lang, "keysHelp"), key: "?" }));
</script>

<aside id="panel" aria-label={t(lang, "panel")} {@attach fromAction(buttonKeys, () => viewer.canvas)}>
  <header class="panel-head">
    <p class="product">{viewer.figure.meta.name} <span class="version">{viewer.figure.meta.version}</span></p>
    <div class="head-tools">
      <button
        class="icon-btn"
        aria-label={t(lang, "keysHelp")}
        aria-keyshortcuts="?"
        onclick={() => (help.open = true)}
        {@attach fromAction(tip, () => helpLabel)}
      >
        <Keyboard size={15} strokeWidth={1.75} />
      </button>
      <ThemeSwitch {viewer} />
    </div>
    <LangChoice {viewer} />
  </header>
  <div class="tabs" role="tablist">
    {#each tabs as tab (tab)}
      {const Icon = $derived(ICONS[tab])}
      <button
        role="tab"
        id="tab-{tab}"
        aria-selected={viewer.tab === tab}
        aria-controls="tab-body"
        tabindex={viewer.tab === tab ? 0 : -1}
        onclick={() => choose(tab)}
        onkeydown={(e) => arrows(e, tab)}
      >
        <span class="tab-icon">
          <Icon size={18} strokeWidth={1.75} />
          {#if tab === "anatomy" && viewer.highlight.size}
            <i class="badge"></i>
          {/if}
        </span>
        {t(lang, tab)}
      </button>
    {/each}
  </div>
  <div
    class="tab-body"
    id="tab-body"
    role="tabpanel"
    aria-labelledby="tab-{viewer.tab}"
    hidden={phone.on && !phone.open}
  >
    {#if phone.on}
      <button
        class="grabber"
        aria-label={t(lang, "lowerSheet")}
        onclick={() => grab()}
        onpointerdown={(e) => (from = e.clientY)}
        onpointerup={(e) => grab(e.clientY - from)}
      ></button>
    {/if}
    <!-- stays mounted, so the search, the open groups and the scroll position survive a visit elsewhere -->
    <div class="tab-pane" hidden={viewer.tab !== "anatomy"}>
      <AnatomyTab {viewer} />
    </div>
    {#key viewer.tab}
      {#if viewer.tab !== "anatomy"}
        <div class="tab-pane">
          {#if viewer.tab === "poses"}
            <PosesTab {viewer} />
          {:else if viewer.tab === "joints"}
            <JointsTab {viewer} />
          {:else if viewer.tab === "moves"}
            <MovesTab {viewer} />
          {:else if viewer.tab === "debug"}
            <DebugTab {viewer} />
          {:else}
            <ViewTab {viewer} />
          {/if}
        </div>
      {/if}
    {/key}
  </div>
  <!-- the model's credit, short; the dialog it opens has it in full (ui/About.svelte) -->
  <footer class="panel-foot">
    <button class="link" aria-haspopup="dialog" onclick={() => (about.open = true)}>{t(lang, "creditShort")}</button>
  </footer>
</aside>
