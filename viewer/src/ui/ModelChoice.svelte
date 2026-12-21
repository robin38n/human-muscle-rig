<script lang="ts" module>
  import Columns2 from "@lucide/svelte/icons/columns-2";
  import Feather from "@lucide/svelte/icons/feather";
  import PersonStanding from "@lucide/svelte/icons/person-standing";

  const MODELS = [
    { id: "full", icon: PersonStanding, label: "modelFull", note: "modelFullNote" },
    { id: "lite", icon: Feather, label: "modelLite", note: "modelLiteNote" },
    { id: "compare", icon: Columns2, label: "modelCompare", note: "modelCompareNote" },
  ] as const;

  /** The model drawn, or the comparison of both. */
  export const modelShown = (viewer: Viewer) =>
    MODELS.find((m) => m.id === (viewer.compare ? "compare" : viewer.figure.variant)) ?? MODELS[0];
</script>

<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { blocked } from "../state/layout";
  import { phone } from "./phone.svelte";
  import { tip } from "./tip";

  // The full model, the lighter one, or both side by side, which a phone has no room for.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const model = $derived(modelShown(viewer));
  function choose(id: (typeof MODELS)[number]["id"]) {
    if (id === "compare") viewer.setCompare(true);
    else viewer.setVariant(id);
  }
</script>

<div class="seg">
  {#each MODELS.filter((m) => m.id !== "compare" || !phone.on) as m (m.id)}
    <button
      aria-pressed={model.id === m.id}
      disabled={m.id === "compare" && blocked(viewer.layout, "models")}
      onclick={() => choose(m.id)}
      use:tip={{ note: t(lang, m.note) }}
    >
      <m.icon size={15} strokeWidth={1.75} />
      {t(lang, m.label)}
    </button>
  {/each}
</div>
{#if blocked(viewer.layout, "models")}
  <p class="reason">{t(lang, "notWithSexes")}</p>
{/if}
