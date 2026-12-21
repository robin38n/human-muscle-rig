<script lang="ts" module>
  import Columns2 from "@lucide/svelte/icons/columns-2";
  import Mars from "@lucide/svelte/icons/mars";
  import Venus from "@lucide/svelte/icons/venus";

  const SEXES = [
    { id: "male", icon: Mars, label: "sexMale", note: "sexMaleNote" },
    { id: "female", icon: Venus, label: "sexFemale", note: "sexFemaleNote" },
    { id: "compare", icon: Columns2, label: "sexCompare", note: "sexCompareNote" },
  ] as const;

  /** The body shown, or the comparison of both. */
  export const sexShown = (viewer: Viewer) =>
    SEXES.find((s) => s.id === (viewer.compareBodies ? "compare" : viewer.figure.body)) ?? SEXES[0];
</script>

<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { blocked } from "../state/layout";
  import { phone } from "./phone.svelte";
  import { tip } from "./tip";

  // The male body, the female one, or both side by side, which a phone has no room for. One comparison at a time, of the
  // models or of the sexes.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const sex = $derived(sexShown(viewer));
  function choose(id: (typeof SEXES)[number]["id"]) {
    if (id === "compare") void viewer.setCompareBodies(true);
    else viewer.setBody(id);
  }
</script>

<div class="seg">
  {#each SEXES.filter((s) => s.id !== "compare" || !phone.on) as s (s.id)}
    <button
      aria-pressed={sex.id === s.id}
      disabled={s.id === "compare" && blocked(viewer.layout, "sexes")}
      onclick={() => choose(s.id)}
      use:tip={{ note: t(lang, s.note) }}
    >
      <s.icon size={15} strokeWidth={1.75} />
      {t(lang, s.label)}
    </button>
  {/each}
</div>
{#if blocked(viewer.layout, "sexes")}
  <p class="reason">{t(lang, "notWithModels")}</p>
{/if}
