<script lang="ts">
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
    valuetext?: string;
    oninput: (value: number) => void;
    onchange?: () => void;
  } = $props();

  const share = (v: number) => (max > min ? (Math.min(max, Math.max(min, v)) - min) / (max - min) : 0);
  const from = $derived(Math.min(share(zero), share(value)));
  const to = $derived(Math.max(share(zero), share(value)));
  const ends = $derived((from === 0 ? "; --at-from: 0%" : "") + (to === 1 ? "; --at-to: 100%" : ""));
  const [low, high] = $derived(free.map(share));
  const shut = $derived(
    (low > 0 ? `; --low: ${low}` : "; --at-low: 0%") + (high < 1 ? `; --high: ${high}` : "; --at-high: 100%"),
  );

  function input(el: HTMLInputElement) {
    oninput(Number(el.value));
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
