<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import type { Snippet } from "svelte";
  import { beside } from "./beside";
  import { disclosure } from "./disclosure";

  // An item of the rail that opens a flyout beside it: a disclosure, which a press outside, focus that leaves and Escape
  // close (ui/disclosure.ts). `label` names it with its state, on the button and beside it while pointed at or focused
  // from the keyboard, with `note` under it; `reason`: why it is off, said the same way; `badge`: a count on it;
  // `onopen`: as the flyout opens.
  let {
    id,
    kind,
    name,
    label = name,
    note = null,
    reason = null,
    badge = null,
    onopen,
    icon,
    children,
  }: {
    id: string;
    kind: string;
    name: string;
    label?: string;
    note?: string | null;
    reason?: string | null;
    badge?: string | null;
    onopen?: () => void;
    icon: Snippet;
    children: Snippet;
  } = $props();
  let open = $state(false);
  const off = $derived(reason !== null);
  const text = $derived(off ? `${name}: ${reason}` : label);
  function toggle() {
    open = !open && !off;
    if (open) onopen?.();
  }
</script>

<div class="rail-item {kind}" {@attach fromAction(disclosure, () => () => (open = false))}>
  <button
    class="rail-button"
    aria-label={text}
    aria-describedby={note ? `${id}-note` : undefined}
    aria-expanded={open && !off}
    aria-controls={id}
    aria-disabled={off || undefined}
    onclick={toggle}
  >
    {@render icon()}
    {#if badge && !off}
      <span class="tally num" aria-hidden="true">{badge}</span>
    {/if}
  </button>
  <span class="rail-label" aria-hidden="true">
    {text}
    {#if note}<small id="{id}-note">{note}</small>{/if}
  </span>
  {#if open && !off}
    <div class="popover float" {id} role="group" aria-label={name} {@attach fromAction(beside)}>
      {@render children()}
    </div>
  {/if}
</div>
