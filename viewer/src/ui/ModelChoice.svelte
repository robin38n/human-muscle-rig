<script lang="ts" module>
  import Columns2 from "@lucide/svelte/icons/columns-2";
  import Feather from "@lucide/svelte/icons/feather";
  import PersonStanding from "@lucide/svelte/icons/person-standing";

  const MODELS = [
    { id: "full", icon: PersonStanding, label: "modelFull", note: "modelFullNote" },
    { id: "lite", icon: Feather, label: "modelLite", note: "modelLiteNote" },
    { id: "compare", icon: Columns2, label: "modelCompare", note: "modelCompareNote" },
  ] as const;

  /** The model chosen, also while the one before is still drawn in its place, or the comparison of both. */
  export function modelShown(viewer: Viewer) {
    const { variant, compare } = viewer.comingModel ?? { variant: viewer.figure.variant, compare: viewer.compare };
    return MODELS.find((m) => m.id === (compare ? "compare" : variant)) ?? MODELS[0];
  }
</script>

<script lang="ts">
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { blocked } from "../state/layout";
  import Absent from "./Absent.svelte";
  import Seg from "./Seg.svelte";

  // The full model, the lighter one, or, with `compare`, both side by side.
  let { viewer, labelledby, compare = true }: { viewer: Viewer; labelledby?: string; compare?: boolean } = $props();
  const lang = $derived(viewer.lang);
  const model = $derived(modelShown(viewer));
  function choose(id: (typeof MODELS)[number]["id"]) {
    if (id === "compare") viewer.setCompare(true);
    else viewer.setVariant(id);
  }
</script>

<Seg
  options={MODELS.filter((m) => m.id !== "compare" || compare).map((m) => ({
    id: m.id,
    icon: m.icon,
    text: t(lang, m.label),
    note: t(lang, m.note),
    off: m.id === "compare" && blocked(viewer.layout, "models"),
  }))}
  value={model.id}
  onchoose={choose}
  {labelledby}
/>
{#if blocked(viewer.layout, "models")}
  <p class="reason">{t(lang, "notWithSexes")}</p>
{/if}
<Absent {viewer} part="lite" />
