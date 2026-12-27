<script lang="ts">
  import { fromAction } from "svelte/attachments";
  import FolderOpen from "@lucide/svelte/icons/folder-open";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { say } from "./shared.svelte";
  import { tip } from "./tip";

  // "Open file": a motion file of one's own, whose poses and moves then lead the lists. At the foot of both lists and
  // in Joints; why a file could not be opened goes to the tab that shows it (`onproblem`, "" once one opens).
  let { viewer, onproblem }: { viewer: Viewer; onproblem: (text: string) => void } = $props();
  const lang = $derived(viewer.lang);
  let input: HTMLInputElement | undefined = $state();

  async function choose() {
    const file = input?.files?.[0];
    if (!file) return;
    input!.value = ""; // the same file can be chosen again
    try {
      viewer.figure.motion.openFile(await file.text(), file.name);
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
