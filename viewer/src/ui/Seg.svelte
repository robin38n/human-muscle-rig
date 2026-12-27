<script lang="ts" generics="Id extends string | number | boolean">
  import { fromAction } from "svelte/attachments";
  import type { Component } from "svelte";
  import type { Lang } from "../engine/meta";
  import { tip } from "./tip";

  // One of a few: a button each, the chosen one pressed; a group for assistive technology where it is named.
  let {
    options,
    value,
    onchoose,
    label,
    labelledby,
  }: {
    options: {
      id: Id;
      text: string;
      icon?: Component<{ size?: number; strokeWidth?: number }>;
      note?: string;
      off?: boolean;
      lang?: Lang;
    }[];
    value: Id;
    onchoose: (id: Id) => void;
    label?: string;
    labelledby?: string;
  } = $props();
</script>

<div class="seg" role={label || labelledby ? "group" : undefined} aria-label={label} aria-labelledby={labelledby}>
  {#each options as option (option.id)}
    <button
      aria-pressed={value === option.id}
      disabled={option.off}
      lang={option.lang}
      onclick={() => onchoose(option.id)}
      {@attach fromAction(tip, () => (option.note ? { note: option.note } : null))}
    >
      {#if option.icon}
        <option.icon size={15} strokeWidth={1.75} />
      {/if}
      {option.text}
    </button>
  {/each}
</div>
