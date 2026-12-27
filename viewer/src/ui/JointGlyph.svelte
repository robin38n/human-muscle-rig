<script lang="ts">
  // The mark of a joint as the figure shows it: a dot to drag, a ring for a joint that only turns.
  let { color, pivot = false }: { color: string; pivot?: boolean } = $props();
</script>

<svg class={["joint-glyph", { pivot }]} width="16" height="16" viewBox="-9 -9 18 18" aria-hidden="true">
  <circle class="rim" r="8" />
  <circle class="dot" r="5.5" style="--c: {color}" />
</svg>
