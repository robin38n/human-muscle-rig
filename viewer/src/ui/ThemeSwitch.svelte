<script lang="ts">
  import Monitor from "@lucide/svelte/icons/monitor";
  import Moon from "@lucide/svelte/icons/moon";
  import Sun from "@lucide/svelte/icons/sun";
  import { t } from "../i18n";
  import { THEME_CHOICES, THEME_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";

  // One button that shows the theme in use and opens the three to choose from: the panel head has no
  // room for more. The menu behaves like the ones in the toolbar.
  let { viewer }: { viewer: Viewer } = $props();
  const ICONS = { light: Sun, dark: Moon, system: Monitor };
  const lang = $derived(viewer.lang);
  const Current = $derived(ICONS[viewer.theme]);
  const label = $derived(`${t(lang, "theme")}: ${t(lang, THEME_TEXT[viewer.theme])}`);
  let open = $state(false);
  let menu: HTMLElement | undefined = $state();

  function outside(e: MouseEvent) {
    if (open && !menu?.contains(e.target as Node)) open = false;
  }
  function key(e: KeyboardEvent) {
    if (e.key === "Escape") open = false;
  }
</script>

<svelte:window onpointerdown={outside} onkeydown={key} />

<div class="menu theme" bind:this={menu}>
  <button
    class="icon-btn"
    aria-label={label}
    title={label}
    aria-expanded={open}
    aria-haspopup="true"
    onclick={() => (open = !open)}
  >
    <Current size={15} strokeWidth={1.75} />
  </button>
  {#if open}
    <div class="popover float" role="group" aria-label={t(lang, "theme")}>
      {#each THEME_CHOICES as choice (choice)}
        {@const Icon = ICONS[choice]}
        <button
          class="choice"
          value={choice}
          aria-pressed={viewer.theme === choice}
          onclick={() => viewer.setTheme(choice)}
        >
          <Icon size={15} strokeWidth={1.75} />{t(lang, THEME_TEXT[choice])}
        </button>
      {/each}
    </div>
  {/if}
</div>
