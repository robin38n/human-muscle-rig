<script lang="ts">
  import type { Lang, Mode } from "../engine/meta";
  import { groupsByLayer, label } from "../selection";
  import type { Viewer } from "../state.svelte";
  import GroupItem from "./GroupItem.svelte";

  let { viewer, hidden = false }: { viewer: Viewer; hidden?: boolean } = $props();
  const meta = $derived(viewer.meta);

  const MODES: [Mode, string][] = [
    ["normal", "Normal"],
    ["xray", "X-ray"],
    ["isolate", "Isolate"],
  ];
  const LANGS: Lang[] = ["en", "de"];
  const LAYER_TITLE: Record<string, Record<Lang, string>> = {
    muscles: { en: "Muscles", de: "Muskeln" },
    bones: { en: "Bones", de: "Knochen" },
    connective: { en: "Tendons and fasciae", de: "Sehnen und Faszien" },
    shell: { en: "Head, hands and feet", de: "Kopf, Hände und Füße" },
  };

  const sections = $derived(groupsByLayer(meta));
  const clips = $derived([null, ...meta.clips.map((c) => c.name)]); // null: the rest pose
  const poses = $derived(Object.keys(meta.poses).filter((name) => name !== "rest")); // `rest` has its button under Clips
  const duration = $derived(viewer.clip ? meta.clips.find((c) => c.name === viewer.clip)!.duration : 0);
</script>

<aside id="panel" {hidden}>
  <section>
    <h2>Layers</h2>
    {#each meta.layers as l (l.id)}
      <label>
        <input
          type="checkbox"
          checked={viewer.layers[l.id]}
          onchange={(e) => viewer.setLayers({ [l.id]: e.currentTarget.checked })}
        />
        {l.id}
      </label>
    {/each}
  </section>

  <section>
    <h2>Mode</h2>
    {#each MODES as [id, text] (id)}
      <label>
        <input type="radio" name="mode" value={id} checked={viewer.mode === id} onchange={() => viewer.setMode(id)} />
        {text}
      </label>
    {/each}
    {#if viewer.mode === "xray"}
      <div class="row">
        Opacity
        <input
          type="range"
          min="0.05"
          max="1"
          step="0.01"
          value={viewer.opacity}
          oninput={(e) => viewer.setMode(viewer.mode, Number(e.currentTarget.value))}
        />
      </div>
    {/if}
  </section>

  <section>
    <h2>Clips</h2>
    <div class="row">
      {#each clips as clip (clip)}
        <button class:on={!viewer.pose && viewer.clip === clip} onclick={() => viewer.selectClip(clip)}>
          {label(clip ?? "rest")}
        </button>
      {/each}
    </div>
    <div class="row">
      <button disabled={!viewer.clip} onclick={() => viewer.togglePlay()}>{viewer.playing ? "Pause" : "Play"}</button>
      <input
        type="range"
        min="0"
        max={duration || 1}
        step="0.01"
        value={viewer.time}
        disabled={!viewer.clip}
        oninput={(e) => viewer.scrub(Number(e.currentTarget.value))}
      />
      <span id="time">{viewer.clip ? `${viewer.time.toFixed(2)} / ${duration.toFixed(1)} s` : ""}</span>
    </div>
  </section>

  <section>
    <h2>Poses</h2>
    <div class="row">
      {#each poses as name (name)}
        <button class:on={viewer.pose === name} onclick={() => viewer.selectPose(name)}>{label(name)}</button>
      {/each}
    </div>
  </section>

  <section>
    <div class="row head">
      <h2>Highlight</h2>
      <div>
        {#each LANGS as code (code)}<button class:on={viewer.lang === code} onclick={() => (viewer.lang = code)}
            >{code}</button
          >{/each}<button onclick={() => viewer.setHighlight([])}>Clear</button>
      </div>
    </div>
    {#each sections as { layer, groups } (layer.id)}
      <div>
        <h3>{LAYER_TITLE[layer.id]?.[viewer.lang] ?? layer.id}</h3>
        {#each groups as view (view.group.id)}
          <GroupItem {viewer} {view} />
        {/each}
      </div>
    {/each}
  </section>
</aside>
