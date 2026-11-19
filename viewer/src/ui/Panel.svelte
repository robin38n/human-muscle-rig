<script lang="ts">
  import BicepsFlexed from "@lucide/svelte/icons/biceps-flexed";
  import Bug from "@lucide/svelte/icons/bug";
  import CirclePlay from "@lucide/svelte/icons/circle-play";
  import PersonStanding from "@lucide/svelte/icons/person-standing";
  import Waypoints from "@lucide/svelte/icons/waypoints";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import { TABS, type Viewer } from "../state.svelte";
  import AnatomyTab from "./AnatomyTab.svelte";
  import DebugTab from "./DebugTab.svelte";
  import JointsTab from "./JointsTab.svelte";
  import MovesTab from "./MovesTab.svelte";
  import PosesTab from "./PosesTab.svelte";
  import ThemeSwitch from "./ThemeSwitch.svelte";

  let { viewer }: { viewer: Viewer } = $props();
  const LANGS: Lang[] = ["en", "de"];
  const ICONS = { anatomy: BicepsFlexed, poses: PersonStanding, joints: Waypoints, moves: CirclePlay, debug: Bug };
  const lang = $derived(viewer.lang);

  // the arrow keys move from tab to tab
  function arrows(e: KeyboardEvent) {
    const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!step) return;
    const next = TABS[(TABS.indexOf(viewer.tab) + step + TABS.length) % TABS.length];
    viewer.setTab(next);
    document.getElementById(`tab-${next}`)?.focus();
  }
</script>

<aside id="panel">
  <header class="panel-head">
    <p class="product">{viewer.meta.name} <span class="version">{viewer.meta.version}</span></p>
    <ThemeSwitch {viewer} />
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
        onkeydown={arrows}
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
</aside>
