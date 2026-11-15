import * as THREE from "three";
import { createPaletteTexture, paintPalette } from "./palette.js";
import { loadModel, setLayerVisibility, setMode, setPose, skinnedPositions } from "./model.js";
import { createView } from "./view.js";
import { buildUi } from "./ui.js";

const ASSETS = "./assets/";

async function fetchMeta() {
  const res = await fetch(`${ASSETS}human-muscle-rig.json`);
  if (!res.ok) throw new Error(`metadata not found (${res.status})`);
  return res.json();
}

function showHint(error) {
  const hint = document.getElementById("hint");
  hint.hidden = false;
  hint.replaceChildren(
    `Could not load the model (${error.message}). Build it, then run:`,
    Object.assign(document.createElement("code"), { textContent: "npm run vendor && npm run viewer:assets" }),
  );
}

async function init() {
  const meta = await fetchMeta();
  const scene = new THREE.Scene();
  const texture = createPaletteTexture(meta.palette);
  const veilTexture = createPaletteTexture(meta.palette); // x-ray veil: same colours, never cut out
  // The compressed build is the default; ?glb=<file name> loads another one from the assets folder.
  const requested = new URLSearchParams(location.search).get("glb");
  const file = /^[\w.-]+\.glb$/.test(requested ?? "") ? requested : meta.files.glbMeshopt;
  const model = await loadModel(ASSETS + file, meta, texture, veilTexture);
  scene.add(model.scene);
  const view = createView(document.getElementById("view"), scene);

  const app = {
    meta, mode: "normal", opacity: 0.22, highlight: new Set(),
    clip: null, time: 0, playing: false, pose: null,
  };
  let ui = null;
  const dirty = () => (view.state.dirty = true);

  // In the normal view a muscle hidden under its aponeurosis lights that up in its place.
  const cellOf = new Map(meta.structures.map((s) => [s.id, s.cell]));
  const surfaceOf = new Map(meta.structures.map((s) => [s.cell, (s.surface ?? []).map((id) => cellOf.get(id))]));
  function painted() {
    if (app.mode !== "normal") return app.highlight;
    return new Set([...app.highlight].flatMap((c) => [c, ...(surfaceOf.get(c) ?? [])]));
  }
  function repaint() {
    const highlight = painted();
    paintPalette(texture, meta, { highlight, solidOnly: app.mode !== "normal" });
    paintPalette(veilTexture, meta, { highlight });
    ui?.refreshHighlight();
    dirty();
  }
  function applyMode(mode, opacity = app.opacity) {
    if (!["normal", "xray", "isolate"].includes(mode)) throw new Error(`unknown mode ${mode}`);
    app.mode = mode;
    app.opacity = opacity;
    setMode(model, mode, opacity);
    repaint();
    ui?.syncMode(mode);
  }
  // A clip at a time, a static pose of the metadata by name, or the rest pose.
  function applyPose(clip, time, pose = null) {
    if (pose && !meta.poses[pose]) throw new Error(`unknown pose ${pose}`);
    app.clip = clip;
    app.time = time;
    app.pose = clip ? null : pose;
    setPose(model, clip, time, app.pose && meta.poses[app.pose]);
    ui?.refreshPlayback(app);
    dirty();
  }
  function setHighlight(cells) {
    app.highlight = new Set(cells);
    repaint();
  }

  Object.assign(app, {
    setMode: applyMode,
    setHighlight,
    setLayers(flags) {
      setLayerVisibility(model, flags);
      ui?.syncLayers(flags);
      dirty();
    },
    toggleHighlight(cells) {
      const all = cells.every((c) => app.highlight.has(c));
      const next = new Set(app.highlight);
      for (const c of cells) all ? next.delete(c) : next.add(c);
      setHighlight([...next]);
    },
    selectClip(clip) {
      app.playing = clip !== null;
      applyPose(clip, 0);
    },
    selectPose(pose) {
      app.playing = false;
      applyPose(null, 0, pose);
    },
    togglePlay() {
      app.playing = !app.playing;
      ui?.refreshPlayback(app);
    },
    scrub(time) {
      app.playing = false;
      applyPose(app.clip, time);
    },
  });

  applyMode("normal");
  applyPose(null, 0, meta.poses.stand ? "stand" : null); // relaxed stance; `rest` is the anatomical position
  ui = buildUi(app);
  ui.refreshPlayback(app);

  // Render on demand; advance the clip while playing.
  let last = performance.now();
  (function frame(now) {
    const dt = (now - last) / 1000;
    last = now;
    if (app.playing && app.clip) {
      const dur = model.clips.get(app.clip).duration;
      applyPose(app.clip, (app.time + dt) % dur);
    }
    if (view.state.dirty) view.render();
    requestAnimationFrame(frame);
  })(last);

  Object.assign(window.hmr, {
    setMode: applyMode,
    setHighlight,
    setLayers: app.setLayers,
    setPose({ clip, time = 0, pose }) {
      app.playing = false;
      applyPose(clip ?? null, time, pose ?? null);
    },
    setView: view.setView,
    render: view.render,
    skinnedPositions: (layer, indices) => skinnedPositions(model, layer, indices),
    setUiVisible: (on) => {
      ui.setVisible(on);
      document.getElementById("hint").hidden = true;
    },
  });
}

window.hmr = {};
window.hmr.ready = init();
window.hmr.ready.catch((e) => {
  console.error(e);
  showHint(e);
});
