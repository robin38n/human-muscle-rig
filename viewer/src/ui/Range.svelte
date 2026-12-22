<script lang="ts">
  // A slider whose track is filled from `zero` to the value: from the start by default, from the neutral
  // position for an angle. Outside `free`, where the value cannot go now, the track is faint.
  let {
    min,
    max,
    step = 1,
    free = [min, max],
    value,
    zero = min,
    label,
    valuetext,
    oninput,
    onchange,
  }: {
    min: number;
    max: number;
    step?: number;
    free?: [number, number];
    value: number;
    zero?: number;
    label?: string;
    valuetext?: string; // the value as words read it: with its unit
    oninput: (value: number) => void;
    onchange?: () => void;
  } = $props();

  const share = (v: number) => (max > min ? (Math.min(max, Math.max(min, v)) - min) / (max - min) : 0);
  const from = $derived(Math.min(share(zero), share(value)));
  const to = $derived(Math.max(share(zero), share(value)));
  // a fill that starts or ends at an end of the range runs to the end of the track, under the thumb's half
  const ends = $derived((from === 0 ? "; --at-from: 0%" : "") + (to === 1 ? "; --at-to: 100%" : ""));
  const [low, high] = $derived(free.map(share));
  const shut = $derived(
    (low > 0 ? `; --low: ${low}` : "; --at-low: 0%") + (high < 1 ? `; --high: ${high}` : "; --at-high: 100%"),
  );

  function input(el: HTMLInputElement) {
    oninput(Number(el.value));
    // a value that was not taken as asked (a joint at its limit) puts the thumb back where the value is
    if (Number(el.value) !== value) el.value = String(value);
  }
</script>

<input
  class="range"
  type="range"
  {min}
  {max}
  {step}
  {value}
  aria-label={label}
  aria-valuetext={valuetext}
  style="--from: {from}; --to: {to}{ends}{shut}"
  oninput={(e) => input(e.currentTarget)}
  onchange={() => onchange?.()}
/>
