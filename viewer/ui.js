// Plain-DOM control panel. `app` supplies state and actions (see main.js).
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

export function buildUi(app) {
  const { meta } = app;
  const panel = document.getElementById("panel");
  const footer = document.getElementById("footer");
  let lang = "en";
  const highlightRefreshers = [];
  const langRefreshers = [];

  const section = (title, ...kids) => el("section", {}, el("h2", { textContent: title }), ...kids);

  // Layers
  const layerBoxes = meta.layers.map((l) => {
    const box = el("input", { type: "checkbox", checked: true });
    box.addEventListener("change", () => app.setLayers({ [l.id]: box.checked }));
    return el("label", {}, box, l.id);
  });

  // Mode + opacity
  const opacity = el("input", { type: "range", min: 0.05, max: 1, step: 0.01, value: app.opacity });
  const opacityRow = el("div", { className: "row" }, "Opacity", opacity);
  const syncOpacityRow = () => (opacityRow.hidden = app.mode !== "xray");
  opacity.addEventListener("input", () => app.setMode(app.mode, Number(opacity.value)));
  const modes = [["normal", "Normal"], ["xray", "X-ray"], ["isolate", "Isolate"]].map(([id, text]) => {
    const radio = el("input", { type: "radio", name: "mode", value: id, checked: id === app.mode });
    radio.addEventListener("change", () => app.setMode(id, Number(opacity.value)));
    return el("label", {}, radio, text);
  });
  syncOpacityRow();

  // Clips
  const play = el("button", { textContent: "Play" });
  const scrub = el("input", { type: "range", min: 0, max: 1, step: 0.01, value: 0 });
  const timeLabel = el("span", { id: "time" });
  const label = (id) => id.replaceAll("_", " ");
  const clipButtons = [["rest", null], ...meta.clips.map((c) => [c.name, c.name])].map(([text, clip]) => {
    const b = el("button", { textContent: label(text) });
    b.dataset.clip = clip ?? "";
    b.addEventListener("click", () => app.selectClip(clip));
    return b;
  });
  // Static poses of the metadata; `rest` already has its button above.
  const poseButtons = Object.keys(meta.poses).filter((name) => name !== "rest").map((name) => {
    const b = el("button", { textContent: label(name) });
    b.dataset.pose = name;
    b.addEventListener("click", () => app.selectPose(name));
    return b;
  });
  play.addEventListener("click", () => app.togglePlay());
  scrub.addEventListener("input", () => app.scrub(Number(scrub.value)));

  // Language switch
  const langButtons = ["en", "de"].map((code) => {
    const b = el("button", { textContent: code });
    b.addEventListener("click", () => {
      lang = code;
      langRefreshers.forEach((f) => f());
      langButtons.forEach((x) => x.classList.toggle("on", x === b));
    });
    b.classList.toggle("on", code === lang);
    return b;
  });

  // Groups with their structures
  const SIDE = { right: { en: "right", de: "rechts" }, left: { en: "left", de: "links" } };
  const byId = new Map(meta.structures.map((s) => [s.id, s]));

  function groupView(g) {
    const members = g.structures.map((id) => byId.get(id)).filter(Boolean);
    const cells = members.map((s) => s.cell);
    const name = el("button", { className: "name" });
    const twirl = el("button", { className: "twirl", textContent: "▸", title: "show structures" });
    const list = el("ul", { hidden: true });
    name.addEventListener("click", () => app.toggleHighlight(cells));
    twirl.addEventListener("click", () => {
      list.hidden = !list.hidden;
      twirl.textContent = list.hidden ? "▸" : "▾";
    });

    for (const s of members) {
      const main = el("span");
      const sub = el("small");
      const b = el("button", { type: "button" }, main, sub);
      b.addEventListener("click", () => app.toggleHighlight([s.cell]));
      langRefreshers.push(() => {
        const other = lang === "en" ? "de" : "en";
        const side = SIDE[s.side]?.[lang];
        main.textContent = (s.names[lang] ?? s.names.en) + (side ? ` (${side})` : "");
        sub.replaceChildren(`${s.names[other] ?? ""} · `, el("i", { textContent: s.names.la ?? "" }));
      });
      highlightRefreshers.push(() => b.classList.toggle("on", app.highlight.has(s.cell)));
      list.append(el("li", {}, b));
    }

    langRefreshers.push(() => (name.textContent = `${g.names[lang] ?? g.names.en} (${members.length})`));
    highlightRefreshers.push(() =>
      name.classList.toggle("on", cells.length > 0 && cells.every((c) => app.highlight.has(c))),
    );
    return el("div", { className: "group" }, el("div", { className: "group-head" }, twirl, name), list);
  }

  const clearBtn = el("button", { textContent: "Clear" });
  clearBtn.addEventListener("click", () => app.setHighlight([]));

  // Groups under a heading per layer, in the order of the metadata.
  const LAYER_TITLE = {
    muscles: { en: "Muscles", de: "Muskeln" },
    bones: { en: "Bones", de: "Knochen" },
    connective: { en: "Tendons and fasciae", de: "Sehnen und Faszien" },
    shell: { en: "Head, hands and feet", de: "Kopf, Hände und Füße" },
  };
  const groupSections = meta.layers.map((l) => {
    const groups = meta.groups.filter((g) => byId.get(g.structures[0])?.layer === l.id);
    const title = el("h3");
    langRefreshers.push(() => (title.textContent = LAYER_TITLE[l.id]?.[lang] ?? l.id));
    return groups.length ? el("div", {}, title, ...groups.map(groupView)) : "";
  });

  panel.append(
    section("Layers", ...layerBoxes),
    section("Mode", ...modes, opacityRow),
    section(
      "Clips",
      el("div", { className: "row" }, ...clipButtons),
      el("div", { className: "row" }, play, scrub, timeLabel),
    ),
    section("Poses", el("div", { className: "row" }, ...poseButtons)),
    el("section", {},
      el("div", { className: "row head" }, el("h2", { textContent: "Highlight" }), el("div", {}, ...langButtons, clearBtn)),
      ...groupSections,
    ),
  );
  langRefreshers.forEach((f) => f());
  highlightRefreshers.forEach((f) => f());
  footer.textContent = meta.attribution;
  panel.hidden = footer.hidden = false;

  return {
    refreshHighlight: () => highlightRefreshers.forEach((f) => f()),
    refreshPlayback({ clip, time, playing, pose }) {
      const dur = clip ? meta.clips.find((c) => c.name === clip).duration : 0;
      play.textContent = playing ? "Pause" : "Play";
      play.disabled = scrub.disabled = !clip;
      scrub.max = dur || 1;
      scrub.value = time;
      timeLabel.textContent = clip ? `${time.toFixed(2)} / ${dur.toFixed(1)} s` : "";
      clipButtons.forEach((b) => b.classList.toggle("on", !pose && b.dataset.clip === (clip ?? "")));
      poseButtons.forEach((b) => b.classList.toggle("on", b.dataset.pose === pose));
    },
    syncMode(mode) {
      modes.forEach((l) => (l.firstChild.checked = l.firstChild.value === mode));
      syncOpacityRow();
    },
    syncLayers(flags) {
      meta.layers.forEach((l, i) => {
        if (l.id in flags) layerBoxes[i].firstChild.checked = !!flags[l.id];
      });
    },
    setVisible(on) {
      panel.hidden = footer.hidden = !on;
    },
  };
}
