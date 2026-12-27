<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import Monitor from "@lucide/svelte/icons/monitor";
  import Moon from "@lucide/svelte/icons/moon";
  import Sun from "@lucide/svelte/icons/sun";
  import { t } from "../i18n";
  import { THEME_CHOICES, THEME_TEXT } from "../look";
  import type { Viewer } from "../state.svelte";
  import { disclosure } from "./disclosure";
  import { tip } from "./tip";

  // One button that shows the theme in use and opens the three to choose from: the panel head has no
  // room for more. The menu behaves like the flyouts of the rail over the figure.
  let { viewer }: { viewer: Viewer } = $props();
  const ICONS = { light: Sun, dark: Moon, system: Monitor };
  const lang = $derived(viewer.lang);
  const Current = $derived(ICONS[viewer.theme]);
  const label = $derived(`${t(lang, "theme")}: ${t(lang, THEME_TEXT[viewer.theme])}`);
  let open = $state(false);
</script>

<div class="menu theme" {@attach fromAction(disclosure, () => () => (open = false))}>
  <button
    class="icon-btn"
    aria-label={label}
    aria-expanded={open}
    aria-controls="theme-menu"
    onclick={() => (open = !open)}
    {@attach fromAction(tip, () => label)}
  >
    <Current size={15} strokeWidth={1.75} />
  </button>
  {#if open}
    <div class="popover float" id="theme-menu" role="group" aria-label={t(lang, "theme")}>
      {#each THEME_CHOICES as choice (choice)}
        {const Icon = $derived(ICONS[choice])}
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
