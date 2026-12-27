<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import { type Key, partName, t } from "../i18n";
  import type { Lang } from "../engine/meta";
  import { tip } from "./tip";

  // Two rows of a three-column grid: the legs that bend to their held feet and the arms that bend to their held hands,
  // each limb a switch R or L, open where its place is held (`can`); one that is not stays in the order and says why.
  let {
    lang,
    legs,
    arms,
    reaching,
    can,
    set,
  }: {
    lang: Lang;
    legs: string[];
    arms: string[];
    reaching: string[];
    can: (joint: string) => boolean;
    set: (joint: string, on: boolean) => void;
  } = $props();

  const rows = $derived<{ joints: string[]; label: Key; part: string; on: Key; off: Key; name: string }[]>([
    { joints: legs, label: "reachLegs", part: "hip", on: "reachOn", off: "reachOff", name: "leg" },
    { joints: arms, label: "reachArms", part: "shoulder", on: "reachArmOn", off: "reachArmOff", name: "arm" },
  ]);
</script>

{#each rows as row (row.label)}
  {#if row.joints.length}
    <span class="name">{t(lang, row.label)}</span>
    {#each row.joints as joint (joint)}
      {const limb = $derived(partName(lang, row.part, joint.slice(-1)))}
      {const letter = $derived(joint.endsWith("_r") ? "R" : "L")}
      <button
        class="side"
        aria-label="{letter}, {limb}"
        aria-pressed={reaching.includes(joint)}
        aria-disabled={!can(joint) || undefined}
        onclick={() => can(joint) && set(joint, !reaching.includes(joint))}
        {@attach fromAction(tip, () => ({ note: t(lang, can(joint) ? row.on : row.off, { [row.name]: limb }) }))}
      >
        {letter}
      </button>
    {/each}
  {/if}
{/each}
