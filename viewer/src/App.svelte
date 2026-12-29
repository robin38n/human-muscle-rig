<script lang="ts">
  import { clipName, poseName, t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import About from "./ui/About.svelte";
  import KeysHelp from "./ui/KeysHelp.svelte";
  import { listed, stepTo } from "./ui/lists";
  import Panel from "./ui/Panel.svelte";
  import { filters, help, say } from "./ui/shared.svelte";
  import { onMac, stageKey } from "./ui/stagekeys";
  import Status from "./ui/Status.svelte";

  let { viewer }: { viewer: Viewer } = $props();

  const kind = () => (viewer.tab === "moves" || (viewer.tab !== "poses" && viewer.figure.clip) ? "clips" : "poses");

  function stageKeys(e: KeyboardEvent) {
    const action = stageKey(e, viewer.tab !== "joints");
    if (!action || e.defaultPrevented || !viewer.uiVisible) return;
    e.preventDefault();
    if (e.repeat && !("step" in action || "frame" in action)) return;
    const lang = viewer.lang;
    if ("help" in action) help.open = true;
    else if ("search" in action) document.querySelector<HTMLElement>(".tab-pane:not([hidden]) .search input")?.focus();
    else if ("play" in action) viewer.togglePlay();
    else if ("frame" in action) viewer.stepFrame(action.frame);
    else if ("hide" in action || "isolate" in action) {
      const cells = viewer.solidOnly ? [] : viewer.chosen();
      if (viewer.solidOnly) say(t(lang, viewer.compare ? "notInCompare" : "notOnLite"));
      else if ("isolate" in action && viewer.mode === "isolate") viewer.leaveIsolate();
      else if (!cells.length) say(t(lang, "sayHighlightNone"));
      else if ("hide" in action) viewer.hide(cells);
      else viewer.isolate(cells);
    } else if ("showAll" in action) viewer.showAll();
    else if ("resetAll" in action) viewer.resetAll();
    else if ("otherSide" in action) {
      if (viewer.editing) say(t(lang, "notInJoints"));
      else viewer.setOtherSide(!viewer.otherSide);
    } else {
      const list = kind();
      const name = (key: string) => (list === "poses" ? poseName(lang, key) : clipName(lang, key));
      const groups = listed(viewer.figure.motion.origins, list, filters[list], name);
      const at =
        list === "poses"
          ? (viewer.figure.placing ?? (viewer.figure.clip ? null : viewer.figure.pose))
          : viewer.figure.clip;
      const to = stepTo(groups, at, action.step);
      if (to === null) say(t(lang, action.step < 0 ? "sayListStart" : "sayListEnd"));
      else if (list === "poses") viewer.pickPose(to);
      else void viewer.selectClip(to);
    }
  }

  const mac = onMac();
  function undoKeys(e: KeyboardEvent) {
    if (!(mac ? e.metaKey : e.ctrlKey) || e.altKey || !viewer.uiVisible) return;
    const key = e.key.toLowerCase();
    const again = (key === "z" && e.shiftKey) || (!mac && key === "y" && !e.shiftKey);
    if (key !== "z" && !again) return;
    const typing = 'input:not([type="range"], [type="checkbox"]), textarea, select, [contenteditable]';
    if (e.target instanceof Element && e.target.closest(typing)) return;
    e.preventDefault();
    const done = again ? viewer.redo() : viewer.undo();
    say(t(viewer.lang, again ? (done ? "sayRedone" : "sayNoRedo") : done ? "sayUndone" : "sayNoUndo"));
  }

  $effect(() => {
    const canvas = viewer.canvas;
    canvas.addEventListener("keydown", stageKeys);
    return () => canvas.removeEventListener("keydown", stageKeys);
  });
</script>

<svelte:window onkeydown={undoKeys} />

{#if viewer.uiVisible}
  <Panel {viewer} />
  <Status {viewer} />
  <KeysHelp {viewer} />
  <About {viewer} />
{/if}
