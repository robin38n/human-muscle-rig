<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import FolderOpen from "@lucide/svelte/icons/folder-open";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { say } from "./shared.svelte";
  import { tip } from "./tip";

  const MOST_MEGABYTES = 5;
  let { viewer, onproblem }: { viewer: Viewer; onproblem: (text: string) => void } = $props();
  const lang = $derived(viewer.lang);
  let input: HTMLInputElement | undefined = $state();

  async function choose() {
    const file = input?.files?.[0];
    if (!file) return;
    input!.value = "";
    try {
      if (file.size > MOST_MEGABYTES * 1e6) throw new Error(`larger than ${MOST_MEGABYTES} MB`);
      const text = await file.text();
      viewer.figure.motion.openFile(text, file.name);
      onproblem("");
    } catch (error) {
      const problem = t(lang, "openFailed", { name: file.name, reason: (error as Error).message });
      onproblem(problem);
      say(problem);
    }
  }
</script>

<input type="file" accept=".json,application/json" hidden bind:this={input} onchange={choose} />
<button class="btn" onclick={() => input?.click()} {@attach fromAction(tip, () => ({ note: t(lang, "openFileHint") }))}>
  <FolderOpen size={15} strokeWidth={1.75} />{t(lang, "openFile")}
</button>
