<script lang="ts">
  let { error }: { error: Error } = $props();
</script>

<div id="hint">
  Could not load the model ({error.message}). Build it, then run:
  <code>pnpm viewer</code>
</div>
