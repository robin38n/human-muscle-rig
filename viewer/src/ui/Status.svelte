<script lang="ts">
  import { untrack } from "svelte";
  import type { Viewer } from "../state.svelte";
  import type { Later } from "../state/figure.svelte";
  import { said } from "./shared.svelte";
  import { type Seen, news } from "./status";

  let { viewer }: { viewer: Viewer } = $props();
  const PAUSE = 400;
  let text = $state("");
  let was: Seen | null = null;
  let heard = said.n;
  const waiting = new Map<string, string>();
  let timer: ReturnType<typeof setTimeout> | undefined;

  function queue(items: [string, string][]) {
    if (!items.length) return;
    for (const [kind, line] of items) {
      if (kind === "shown" || kind === "body") waiting.delete("load");
      waiting.delete(kind);
      waiting.set(kind, line);
    }
    clearTimeout(timer);
    timer = setTimeout(sayEvenIfRepeated, PAUSE);
  }

  function sayEvenIfRepeated() {
    const line = [...waiting.values()].join(". ");
    waiting.clear();
    text = "";
    timer = setTimeout(() => (text = line), 50);
  }

  $effect(() => {
    const now: Seen = {
      body: viewer.figure.body,
      coming: viewer.coming,
      pose: viewer.figure.clip ? null : viewer.figure.pose,
      clip: viewer.figure.clip,
      playing: viewer.playing,
      otherSide: viewer.otherSide,
      loading: viewer.figure.loading?.clip ?? null,
      failed: viewer.figure.failed,
      awaited: (Object.keys(viewer.wanted) as Later[])[0] ?? null,
      missing: viewer.figure.missing,
      highlight: viewer.highlight.size,
      hidden: viewer.hidden.size,
      mode: viewer.mode,
      resets: viewer.resets,
      file: viewer.figure.opened?.name ?? null,
    };
    const lang = untrack(() => viewer.lang);
    if (was) queue(news(lang, was, now));
    was = now;
  });

  $effect(() => {
    if (said.n === heard) return;
    heard = said.n;
    queue([["said", said.text]]);
  });

  $effect(() => () => clearTimeout(timer));
</script>

<div class="sr-only" role="status">{text}</div>
