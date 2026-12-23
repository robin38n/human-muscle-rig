<script lang="ts" module>
  import Columns2 from "@lucide/svelte/icons/columns-2";
  import Mars from "@lucide/svelte/icons/mars";
  import Venus from "@lucide/svelte/icons/venus";

  const SEXES = [
    { id: "male", icon: Mars, label: "sexMale", note: "sexMaleNote" },
    { id: "female", icon: Venus, label: "sexFemale", note: "sexFemaleNote" },
    { id: "compare", icon: Columns2, label: "sexCompare", note: "sexCompareNote" },
  ] as const;

  /** The body chosen, also while the one before still stands in its place, or the comparison of both. */
  export const sexShown = (viewer: Viewer) =>
    SEXES.find((s) => s.id === (viewer.compareBodies ? "compare" : (viewer.coming ?? viewer.figure.body))) ?? SEXES[0];
</script>

<script lang="ts">
  import { figureName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { blocked } from "../state/layout";
  import Seg from "./Seg.svelte";
  import { say } from "./shared.svelte";

  // The male body, the female one, or, with `compare`, both side by side. One comparison at a time, of the models or of
  // the sexes.
  let { viewer, labelledby, compare = true }: { viewer: Viewer; labelledby?: string; compare?: boolean } = $props();
  const lang = $derived(viewer.lang);
  const sex = $derived(sexShown(viewer));
  let problem = $state(""); // why the other body cannot be shown
  function choose(id: (typeof SEXES)[number]["id"]) {
    problem = "";
    const shown = id === "compare" ? viewer.setCompareBodies(true) : viewer.setBody(id);
    shown.catch(({ message }: Error) => {
      const name = figureName(lang, id === "compare" ? viewer.otherBody! : id);
      problem = t(lang, "cannotPlace", { name, reason: message });
      say(problem);
    });
  }
</script>

<Seg
  options={SEXES.filter((s) => s.id !== "compare" || compare).map((s) => ({
    id: s.id,
    icon: s.icon,
    text: t(lang, s.label),
    note: t(lang, s.note),
    off: s.id === "compare" && blocked(viewer.layout, "sexes"),
  }))}
  value={sex.id}
  onchoose={choose}
  {labelledby}
/>
{#if blocked(viewer.layout, "sexes")}
  <p class="reason">{t(lang, "notWithModels")}</p>
{/if}
{#if problem}
  <p class="reason">{problem}</p>
{/if}
