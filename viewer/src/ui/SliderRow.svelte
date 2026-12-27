<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import RotateCcw from "@lucide/svelte/icons/rotate-ccw";
  import type { Lang } from "../engine/meta";
  import { t } from "../i18n";
  import Range from "./Range.svelte";
  import { tip } from "./tip";

  // A slider of the joint panel: its name, its value in words and the way back to where the editing started.
  let {
    lang,
    name,
    text,
    min,
    max,
    step = 1,
    free,
    value,
    zero,
    changed,
    oninput,
    onchange,
    onreset,
  }: {
    lang: Lang;
    name: string;
    text: string;
    min: number;
    max: number;
    step?: number;
    /** The part of the range the value can take now. */
    free?: [number, number];
    value: number;
    zero?: number;
    /** Whether the value differs from where the editing started. */
    changed: boolean;
    oninput: (value: number) => void;
    onchange?: () => void;
    onreset: () => void;
  } = $props();
  const back = $derived(t(lang, "resetValue", { name }));
</script>

<div class="slider">
  <span class="label">{name}</span>
  <span class="value num">{text}</span>
  <button class="undo" disabled={!changed} aria-label={back} onclick={onreset} {@attach fromAction(tip, () => back)}>
    <RotateCcw size={13} strokeWidth={1.75} />
  </button>
  <Range label={name} valuetext={text} {min} {max} {step} {free} {value} {zero} {oninput} {onchange} />
</div>
