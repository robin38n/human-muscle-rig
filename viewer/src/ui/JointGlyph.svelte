<script lang="ts">
  // The mark of a joint as the figure shows it: a dot to drag, a ring for a joint that only turns.
  let { color, pivot = false, size = 16 }: { color: string; pivot?: boolean; size?: number } = $props();
</script>

<svg class="joint-glyph" class:pivot width={size} height={size} viewBox="-9 -9 18 18" aria-hidden="true">
  <circle class="rim" r="8" />
  <circle class="dot" r="5.5" style="--c: {color}" />
</svg>
