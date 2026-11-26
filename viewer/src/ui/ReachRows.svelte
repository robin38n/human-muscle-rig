<script lang="ts">
  import { type Key, partName, t } from "../i18n";
  import type { Lang } from "../engine/meta";

  // Two rows of a three-column grid: the legs that bend to their held feet and the arms that bend to their held hands,
  // each limb a switch R or L, open where its place is held (`can`).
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
      {@const limb = partName(lang, row.part, joint.slice(-1))}
      <button
        class="side"
        aria-pressed={reaching.includes(joint)}
        disabled={!can(joint)}
        title={t(lang, can(joint) ? row.on : row.off, { [row.name]: limb })}
        onclick={() => set(joint, !reaching.includes(joint))}
      >
        {joint.endsWith("_r") ? "R" : "L"}
      </button>
    {/each}
  {/if}
{/each}
