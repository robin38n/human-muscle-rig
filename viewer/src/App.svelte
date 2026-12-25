<script lang="ts">
  import { clipName, poseName, t } from "./i18n";
  import type { Viewer } from "./state.svelte";
  import About from "./ui/About.svelte";
  import KeysHelp from "./ui/KeysHelp.svelte";
  import { type Step, listed, stepTo } from "./ui/lists";
  import Panel from "./ui/Panel.svelte";
  import { filters, help, say } from "./ui/shared.svelte";
  import { onMac, stageKey } from "./ui/stagekeys";
  import Status from "./ui/Status.svelte";

  // The panel, the status region, the keyboard help and the credit, and the keys on the stage that step through the lists and drive
  // the player. The stage's view keys are the view's (3.8-V8b); each handler leaves the other's keys alone.
  let { viewer }: { viewer: Viewer } = $props();

  // The list the stage steps through: the open tab's, else the moves while one is chosen, else the poses.
  const kind = () => (viewer.tab === "moves" || (viewer.tab !== "poses" && viewer.figure.clip) ? "clips" : "poses");

  function stageKeys(e: KeyboardEvent) {
    const action = stageKey(e, viewer.tab !== "joints");
    if (!action || e.defaultPrevented || !viewer.uiVisible) return;
    e.preventDefault();
    if (e.repeat && !("step" in action || "frame" in action)) return; // held, only what steps goes on
    const lang = viewer.lang;
    if ("help" in action) help.open = true;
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
      if (to === null) say(t(lang, back(action.step) ? "sayListStart" : "sayListEnd"));
      else if (list === "poses") viewer.pickPose(to);
      else void viewer.selectClip(to);
    }
  }
  const back = (step: Step) => ("by" in step ? step.by < 0 : "group" in step ? step.group < 0 : step.to === "first");

  // Cmd+Z (Ctrl+Z) undoes an edit of the own pose or the clip being made, or a change of what is drawn (state/undo.ts),
  // Shift with it (or Ctrl+Y) redoes it; a text field keeps its own undo.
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
