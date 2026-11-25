<script lang="ts">
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import { anchorName, fallback, partName, t } from "../i18n";
  import type { Viewer } from "../state.svelte";

  // What each place on the body is held on, right and left, and the legs that bend to their held feet.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the anchors of the metadata by their name without the side, the right one first
  const rows = $derived.by(() => {
    const out: { name: string; anchors: string[] }[] = [];
    for (const anchor of viewer.placer.anchors.keys()) {
      const name = anchor.replace(/_[rl]$/, "");
      const row = out.find((r) => r.name === name);
      if (row) row.anchors.push(anchor);
      else out.push({ name, anchors: [anchor] });
    }
    return out; // the metadata lists the right one of a pair first
  });
  const legs = $derived(["thigh_r", "thigh_l"].filter((thigh) => viewer.rig.index.has(thigh)));
  const choiceName = (on: string) =>
    on === "floor" ? t(lang, "floor") : on === "pin" ? t(lang, "pinned") : fallback(on);
  const sideName = (anchor: string, name: string) =>
    anchorName(lang, name) +
    (anchor.endsWith("_r") ? ` (${t(lang, "right")})` : anchor.endsWith("_l") ? ` (${t(lang, "left")})` : "");
</script>

<div class="anchors">
  <span></span>
  <span class="col">{t(lang, "right")}</span>
  <span class="col">{t(lang, "left")}</span>
  {#each rows as row (row.name)}
    <span class="name">{anchorName(lang, row.name)}</span>
    {#each row.anchors as anchor (anchor)}
      {@const on = viewer.heldOn(anchor)}
      <label class="select" class:on={on !== null} class:both={row.anchors.length === 1}>
        <select
          aria-label={t(lang, "heldOn", { anchor: sideName(anchor, row.name) })}
          title={t(lang, "heldOn", { anchor: sideName(anchor, row.name) })}
          value={on ?? ""}
          onchange={(e) => viewer.setHold(anchor, e.currentTarget.value || null)}
        >
          <option value="">{t(lang, "notHeldName")}</option>
          {#each viewer.holdChoices(anchor) as choice (choice)}
            <option value={choice}>{choiceName(choice)}</option>
          {/each}
        </select>
        <span class="shown">{on === null ? t(lang, "notHeld") : choiceName(on)}</span>
        <ChevronDown size={12} />
      </label>
    {/each}
  {/each}
  <span class="name">{t(lang, "reachLegs")}</span>
  {#each legs as thigh (thigh)}
    {@const leg = partName(lang, "hip", thigh.slice(-1))}
    <button
      class="side"
      aria-pressed={viewer.reach.includes(thigh)}
      disabled={!viewer.canReach(thigh)}
      title={t(lang, viewer.canReach(thigh) ? "reachOn" : "reachOff", { leg })}
      onclick={() => viewer.setReach(thigh, !viewer.reach.includes(thigh))}
    >
      {thigh.endsWith("_r") ? "R" : "L"}
    </button>
  {/each}
</div>
<p class="hint">{t(lang, "holdsHint")}</p>
