<script lang="ts">
  import ChevronDown from "@lucide/svelte/icons/chevron-down";
  import { anchorName, fallback, t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import ReachRows from "./ReachRows.svelte";

  // What each place on the body is held on, right and left, and the legs and arms that bend to their held places.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  // the anchors of the metadata by their name without the side, the right one first
  const rows = $derived.by(() => {
    const out: { name: string; anchors: string[] }[] = [];
    for (const anchor of viewer.figure.placer.anchors.keys()) {
      const name = anchor.replace(/_[rl]$/, "");
      const row = out.find((r) => r.name === name);
      if (row) row.anchors.push(anchor);
      else out.push({ name, anchors: [anchor] });
    }
    return out; // the metadata lists the right one of a pair first
  });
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
      {const on = $derived(viewer.figure.own.heldOn(anchor))}
      <label class={["select", { on: on !== null, both: row.anchors.length === 1 }]}>
        <select
          aria-label={t(lang, "heldOn", { anchor: sideName(anchor, row.name) })}
          value={on ?? ""}
          onchange={(e) => viewer.figure.setHold(anchor, e.currentTarget.value || null)}
        >
          <option value="">{t(lang, "notHeldName")}</option>
          {#each viewer.figure.holdChoices(anchor) as choice (choice)}
            <option value={choice}>{choiceName(choice)}</option>
          {/each}
        </select>
        <span class="shown">{on === null ? t(lang, "notHeld") : choiceName(on)}</span>
        <ChevronDown size={12} />
      </label>
    {/each}
  {/each}
  <ReachRows
    {lang}
    legs={viewer.figure.own.legs}
    arms={viewer.figure.own.arms}
    reaching={viewer.figure.own.reach}
    can={(joint) => viewer.figure.own.canReach(joint)}
    set={(joint, on) => viewer.figure.own.setReach(joint, on)}
  />
</div>
<p class="hint">{t(lang, "holdsHint")}</p>
