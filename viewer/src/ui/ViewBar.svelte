<script lang="ts">
  import House from "@lucide/svelte/icons/house";
  import Minus from "@lucide/svelte/icons/minus";
  import Plus from "@lucide/svelte/icons/plus";
  import Rotate3d from "@lucide/svelte/icons/rotate-3d";
  import ScanSearch from "@lucide/svelte/icons/scan-search";
  import { CAMERA_KEYS, ariaKeys, keyText } from "../engine/navigate";
  import { t } from "../i18n";
  import type { Viewer } from "../state.svelte";
  import { holdable } from "./holdable";
  import RailMenu from "./RailMenu.svelte";
  import { roving } from "./roving";
  import { onMac } from "./stagekeys";
  import ViewCube from "./ViewCube.svelte";
  import ViewSteps from "./ViewSteps.svelte";

  // How the figure is looked at, in the stage's top right corner, where CAD has it: the cube of its sides, and under it
  // the way back to the start, what fits the picture, closer and farther (held, they move on), and the menu with every
  // step and view. A toolbar of one stop of Tab, as the rail on the left.
  let { viewer }: { viewer: Viewer } = $props();
  const lang = $derived(viewer.lang);
  const mac = onMac();
  const row = (id: string) => CAMERA_KEYS.find((k) => k.id === id)!;
  const TOOLS = [
    { id: "reset", icon: House },
    { id: "frame", icon: ScanSearch },
    { id: "zoom-in", icon: Plus },
    { id: "zoom-out", icon: Minus },
  ];
  const held = holdable((action, step) => viewer.navigate(action, true, step));
</script>

<div class="view-bar">
  <ViewCube {viewer} />
  <div class="view-tools float" role="toolbar" aria-orientation="vertical" aria-label={t(lang, "viewMenu")} use:roving>
    {#each TOOLS as tool (tool.id)}
      {@const k = row(tool.id)}
      {@const name = t(lang, "withKey", { label: t(lang, k.label), key: keyText(k.keys[0], mac) })}
      <div class="rail-item {tool.id}">
        <button
          class="rail-button"
          aria-label={t(lang, k.label)}
          aria-keyshortcuts={ariaKeys(k.keys)}
          use:held={k.action}
        >
          <tool.icon size={16} strokeWidth={1.75} />
        </button>
        <span class="rail-label" aria-hidden="true">{name}</span>
      </div>
    {/each}
    <RailMenu id="view-menu" kind="view-menu" name={t(lang, "viewMenu")} note={t(lang, "viewMenuNote")}>
      {#snippet icon()}
        <Rotate3d size={16} strokeWidth={1.75} />
      {/snippet}
      <ViewSteps {viewer} />
    </RailMenu>
  </div>
</div>
