<script lang="ts">
  import BicepsFlexed from "@lucide/svelte/icons/biceps-flexed";
  import Bug from "@lucide/svelte/icons/bug";
  import CirclePlay from "@lucide/svelte/icons/circle-play";
  import Keyboard from "@lucide/svelte/icons/keyboard";
  import SquareUserRound from "@lucide/svelte/icons/square-user-round";
  import Waypoints from "@lucide/svelte/icons/waypoints";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import { TABS, type Tab, type Viewer } from "../state.svelte";
  import AnatomyTab from "./AnatomyTab.svelte";
  import DebugTab from "./DebugTab.svelte";
  import JointsTab from "./JointsTab.svelte";
  import MovesTab from "./MovesTab.svelte";
  import PosesTab from "./PosesTab.svelte";
  import { about, help } from "./shared.svelte";
  import ThemeSwitch from "./ThemeSwitch.svelte";
  import { tip } from "./tip";

  let { viewer }: { viewer: Viewer } = $props();
  const LANGS: Lang[] = ["en", "de"];
  const ICONS = { anatomy: BicepsFlexed, poses: SquareUserRound, joints: Waypoints, moves: CirclePlay, debug: Bug };
  const lang = $derived(viewer.lang);

  // The arrow keys, Home and End move focus from tab to tab; Enter or Space opens the one focused, as entering Joints
  // takes the pose over.
  function arrows(e: KeyboardEvent, tab: Tab) {
    const at = TABS.indexOf(tab);
    const keys: Record<string, number> = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: TABS.length - 1 };
    if (!(e.key in keys)) return;
    e.preventDefault();
    document.getElementById(`tab-${TABS[(keys[e.key] + TABS.length) % TABS.length]}`)?.focus();
  }
  const helpLabel = $derived(t(lang, "withKey", { label: t(lang, "keysHelp"), key: "?" }));
</script>

<aside id="panel" aria-label={t(lang, "panel")}>
  <header class="panel-head">
    <p class="product">{viewer.figure.meta.name} <span class="version">{viewer.figure.meta.version}</span></p>
    <div class="head-tools">
      <button
        class="icon-btn"
        aria-label={t(lang, "keysHelp")}
        aria-keyshortcuts="?"
        onclick={() => (help.open = true)}
        use:tip={helpLabel}
      >
        <Keyboard size={15} strokeWidth={1.75} />
      </button>
      <ThemeSwitch {viewer} />
    </div>
    <div class="seg" role="group" aria-label={t(lang, "language")}>
      {#each LANGS as code (code)}
        <button aria-pressed={lang === code} lang={code} onclick={() => viewer.setLang(code)}>
          {code.toUpperCase()}
        </button>
      {/each}
    </div>
  </header>
  <div class="tabs" role="tablist">
    {#each TABS as tab (tab)}
      {@const Icon = ICONS[tab]}
      <button
        role="tab"
        id="tab-{tab}"
        aria-selected={viewer.tab === tab}
        aria-controls="tab-body"
        tabindex={viewer.tab === tab ? 0 : -1}
        onclick={() => viewer.setTab(tab)}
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
  <div class="tab-body" id="tab-body" role="tabpanel" aria-labelledby="tab-{viewer.tab}">
    <!-- stays mounted, so the search, the open groups and the scroll position survive a visit elsewhere -->
    <div class="tab-pane" hidden={viewer.tab !== "anatomy"}>
      <AnatomyTab {viewer} />
    </div>
    {#if viewer.tab !== "anatomy"}
      <div class="tab-pane">
        {#if viewer.tab === "poses"}
          <PosesTab {viewer} />
        {:else if viewer.tab === "joints"}
          <JointsTab {viewer} />
        {:else if viewer.tab === "moves"}
          <MovesTab {viewer} />
        {:else}
          <DebugTab {viewer} />
        {/if}
      </div>
    {/if}
  </div>
  <!-- the model's credit, short; the dialog it opens has it in full (ui/About.svelte) -->
  <footer class="panel-foot">
    <button class="link" aria-haspopup="dialog" onclick={() => (about.open = true)}>{t(lang, "creditShort")}</button>
  </footer>
</aside>
