import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { cellOf, covered, meta, running, stubBrowser, viewer } from "./harness";

stubBrowser();

// What the pointer does on the figure beside turning it: names, the menu, coming close, and what is taken away.
describe.skipIf(!meta)("the pointer on the figure", () => {
  if (!meta) return; // the body of a skipped block runs too
  const m = meta;
  const [chest, belly] = ["pectoralis_major_sternocostal_r", "rectus_abdominis_r"].map((id) => cellOf(m, id));

  /** A viewer whose chest muscle is drawn, at a height of 1.3 m. */
  const chested = () => {
    const w = viewer(m);
    const there = [new THREE.Vector3(-0.15, 1.2, 0.1), new THREE.Vector3(0, 1.4, 0.15)];
    vi.spyOn(w.v.figure, "cornersOf").mockImplementation((cells) => (cells.has(chest) ? there : []));
    return w;
  };

  it("comes close to what is pressed twice, and shows the whole figure again beside it", () => {
    const { v, view, click, whole } = chested();
    click(chest);
    expect([v.highlight.has(chest), whole()]).toEqual([true, true]);
    click(chest); // the first press of the two takes the highlight away, the second gives it back
    click(chest, 0, true);
    expect(v.highlight).toEqual(new Set([chest]));
    expect(view.sight.target.y).toBeCloseTo(1.3, 1);
    expect(whole()).toBe(false);
    click(null);
    click(null, 0, true);
    expect([v.highlight, whole()]).toEqual([new Set([chest]), true]);
  });

  it.each(["isolate", "xray"] as const)("comes close in %s, where the first press takes it from sight", (mode) => {
    const { v, view, click, whole } = chested();
    v.setHighlight([chest]);
    v.setMode(mode);
    const { span } = view.sight;
    click(chest);
    expect(v.highlight.size).toBe(0);
    click(null, 0, true); // it is not drawn any more
    expect([v.highlight, whole()]).toEqual([new Set([chest]), false]);
    expect(view.sight.span).toBeLessThan(0.5 * span);
  });

  it("comes close to the deep muscle that a red patch shows, as a press on it takes that", () => {
    const { v, click } = viewer(m);
    const patch = m.patches!.find((p) => p.variants.includes("full"))!;
    const deep = cellOf(m, patch.deep[0]);
    v.setHighlight([deep]);
    click(patch.cell);
    click(patch.cell, 0, true);
    expect(v.highlight).toEqual(new Set([deep]));
  });

  it("leads out to the whole figure by Fit, and by the next one to what is highlighted", () => {
    const { v, view, whole } = chested();
    const fit = () => v.navigate({ kind: "frame" });
    v.comeTo([chest]);
    v.navigate({ kind: "orbit", left: 1, up: 0 });
    const { azimuth } = view.sight;
    expect(whole()).toBe(false);
    fit();
    expect([whole(), view.sight.azimuth, v.viewNote!.text]).toEqual([true, azimuth, "framedFigure"]);
    fit();
    expect([whole(), view.sight.azimuth, v.viewNote!.text]).toEqual([false, azimuth, "framedPart"]);
    expect(view.sight.target.y).toBeCloseTo(1.3, 1);
    v.setHighlight([]);
    fit();
    const { sight } = view;
    expect(whole()).toBe(true);
    fit();
    expect(view.sight).toEqual(sight);
    v.setHighlight([chest]);
    v.navigate({ kind: "zoom", factor: 0.4 }); // whole, but small: larger first
    fit();
    expect(view.sight).toEqual(sight);
  });

  it("asks for the menu of a structure, of the cover a patch lies on, and of the view beside the figure", () => {
    const { v, canvas, hits } = viewer(m);
    hits.full = chest;
    v.ask({ x: 10, y: 20 });
    expect(v.asked).toEqual({ cells: [chest], x: 10, y: 20 });
    const patch = m.patches!.find((p) => p.variants.includes("full"))!;
    hits.full = patch.cell;
    v.ask({ x: 10, y: 20 });
    expect(v.asked!.cells).toEqual([cellOf(m, patch.covering)]);
    hits.full = null;
    v.ask({ x: 10, y: 20 });
    expect(v.asked!.cells).toEqual([]);
    v.setHighlight([chest, belly]);
    v.ask(null); // by a key: of what was highlighted last, in the middle of the stage
    expect(v.asked).toEqual({ cells: [belly], x: 400, y: 300, from: canvas });
  });

  it("takes structures away and brings them back, by undo too, and tells a state", async () => {
    const { v } = viewer(m);
    v.setHighlight([chest, belly]);
    v.hide([chest]);
    expect([v.hidden, v.highlight]).toEqual([new Set([chest]), new Set([belly])]);
    v.hide([belly]);
    expect(v.undo()).toBe(true);
    expect(v.hidden).toEqual(new Set([chest]));
    const state = v.state();
    expect(state.hidden).toEqual(["pectoralis_major_sternocostal_r"]);
    v.showAgain([belly]); // it is there: nothing to undo
    expect(v.redo()).toBe(true);
    v.showAll();
    expect([v.hidden.size, v.state().hidden]).toEqual([0, undefined]);

    const { v: other } = viewer(m);
    await other.setState(state);
    expect(other.hidden).toEqual(new Set([chest]));
    other.setVariant("lite"); // one closed surface: nothing can be taken from it
    other.hide([belly]);
    expect(other.hidden).toEqual(new Set([chest]));
  });

  it("isolates what is highlighted, or a structure that is not part of it alone, and goes back to the mode before", () => {
    const { v } = viewer(m);
    const lit = [chest, belly, cellOf(m, "rectus_femoris_r")];
    v.setHighlight(lit);
    v.isolate([belly]);
    expect([v.mode, v.highlight]).toEqual(["isolate", new Set(lit)]);
    v.leaveIsolate();
    expect([v.mode, v.highlight]).toEqual(["normal", new Set(lit)]);
    v.setMode("xray");
    const fourth = cellOf(m, "soleus_l");
    v.isolate([fourth]);
    expect([v.mode, v.highlight]).toEqual(["isolate", new Set([fourth])]);
    v.hide([fourth]);
    v.showAgain([fourth]); // one of them alone: Isolate stays
    expect(v.mode).toBe("isolate");
    v.showAll();
    expect(v.mode).toBe("xray");
    v.setVariant("lite");
    v.isolate([belly]); // the lighter model has the solid view only
    expect(v.mode).toBe("normal");
  });

  describe("with what is taken away", () => {
    const { cells: CELLS, cellPixels, width } = m.palette;
    const inLayer = (layer: string) => m.structures.filter((s) => s.layer === layer).map((s) => s.cell);
    const deep = cellOf(m, "rhomboids_r"); // others lie on it: the shade baked into it is dark
    // a face for each of some cells, in its shade
    const faces = (cells: number[]) =>
      new THREE.BufferGeometry()
        .setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(9 * cells.length), 3))
        .setAttribute(
          "uv",
          new THREE.Float32BufferAttribute(
            cells.flatMap((c) => Array<number[]>(3).fill([(c + 0.5) / CELLS, c === deep ? 0.1 : 0.9])).flat(),
            2,
          ),
        ) // prettier-ignore
        .setIndex([...cells.keys()].flatMap((k) => [3 * k, 3 * k + 1, 3 * k + 2]));
    const full = () => {
      const w = viewer(m);
      const { layers } = w.figures.full;
      const patches = m.patches!.filter((p) => p.variants.includes("full")).map((p) => p.cell);
      for (const id of ["muscles", ...(covered ? ["head_skin"] : [])]) {
        layers[id].mesh.geometry = faces([...inLayer(id === "muscles" ? id : "skin"), ...(id === "muscles" ? patches : [])]); // prettier-ignore
      }
      const drawn = (id = "muscles") => {
        const { index, attributes } = layers[id].mesh.geometry;
        return new Set([...index!.array].map((i) => Math.floor(attributes.uv.getX(i) * CELLS)));
      };
      const pixel = (cell: number) => [...(w.palette.image.data as Uint8Array).slice(4 * cell * cellPixels, 4 * cell * cellPixels + 4)]; // prettier-ignore
      return {
        ...w,
        layers,
        drawn,
        darkest: (cell: number) => pixel(cell)[0],
        alpha: (cell: number) => pixel(cell)[3],
      };
    };
    expect(width).toBe(CELLS * cellPixels);

    it("draws neither it nor the patches on it, and the deep ones under it brighter", () => {
      const { v, drawn, darkest } = full();
      const patch = m.patches!.find((p) => p.variants.includes("full"))!;
      const cover = cellOf(m, patch.covering);
      const [all, dark, other] = [drawn(), darkest(deep), darkest(belly)];
      expect([all.has(cover), all.has(patch.cell)]).toEqual([true, true]);
      v.hide([cover]);
      expect([drawn().has(cover), drawn().has(patch.cell), drawn().has(deep)]).toEqual([false, false, true]);
      expect(darkest(deep)).toBeGreaterThan(1.5 * dark);
      expect(darkest(belly)).toBe(other);
      v.showAll();
      expect([drawn(), darkest(deep)]).toEqual([all, dark]);
    });

    it.skipIf(!covered)("shows what lay under the skin and the fat", () => {
      const { v, layers, alpha } = full();
      const muscle = m.structures.find((s) => s.layer === "muscles" && s.coveredBy?.length)!;
      v.setLayers({ skin: true });
      expect(layers.muscles.visible).toBe(false); // the skin lies over all of it
      v.hide([cellOf(m, "skin")]);
      expect(layers.muscles.visible).toBe(true);
      v.setLayers({ skin: false, fat: true });
      expect(alpha(muscle.cell)).toBe(0);
      v.hide(muscle.coveredBy!.map((id) => cellOf(m, id)));
      expect(alpha(muscle.cell)).toBe(255);
    });

    it.skipIf(!covered)("takes the plain head away too, which stands for the one with a face", () => {
      const { v, drawn } = full();
      const head = cellOf(m, "skin_head");
      v.setHead("plain", false);
      expect(drawn("head_skin").has(head)).toBe(true);
      v.hide([head]);
      expect(drawn("head_skin").has(head)).toBe(false);
    });

    it("leaves the pose alone as it is undone", () => {
      const { v } = full();
      v.setTab("joints");
      v.figure.own.setAngle("forearm_r", "flexion", 50);
      v.hide([chest]);
      v.setTab("poses");
      v.selectPose("handstand");
      expect([v.undo(), v.hidden.size, v.figure.pose]).toEqual([true, 0, "handstand"]);
      expect([v.redo(), v.hidden.size, v.figure.pose]).toEqual([true, 1, "handstand"]);
      v.undo();
      expect(v.undo()).toBe(true); // the edit before it, which brings its pose back
      expect(v.figure.own.angles).not.toBeNull();
    });
  });

  it("names what it rests on, also as the figure moves under it, until it leaves", async () => {
    const stage = viewer(m);
    const { v, canvas, hits } = stage;
    const on: Record<string, (e: object) => void> = {};
    canvas.addEventListener = ((type: string, run: (e: object) => void) => (on[type] = run)) as never;
    const frame = running(stage);
    const move = (x: number) => on.pointermove({ pointerId: 1, pointerType: "mouse", clientX: x, clientY: 40 });
    hits.full = chest;
    move(30);
    frame(20, 2);
    expect(v.pointed).toBeNull(); // it only passes
    frame(20, 8);
    await vi.waitFor(() => expect(v.pointed).toEqual({ cell: chest, x: 30, y: 40 }));
    hits.full = belly;
    move(35);
    expect(v.pointed).toEqual({ cell: chest, x: 35, y: 40 }); // the name goes along
    frame(20, 2);
    await vi.waitFor(() => expect(v.pointed!.cell).toBe(belly));
    hits.full = null;
    v.resetView(); // another picture, though the pointer stays
    frame(20, 20);
    await vi.waitFor(() => expect(v.pointed).toBeNull());
    hits.full = chest;
    move(36);
    frame(20, 8);
    await vi.waitFor(() => expect(v.pointed!.cell).toBe(chest));
    on.pointerleave({});
    expect(v.pointed).toBeNull();
  });

  it("gives the keys what is highlighted, else what is under it: layer after layer at one place", () => {
    const stage = viewer(m);
    const { v, canvas, hits } = stage;
    const on: Record<string, (e: object) => void> = {};
    canvas.addEventListener = ((type: string, run: (e: object) => void) => (on[type] = run)) as never;
    running(stage);
    const under = ["rectus_femoris_r", "vastus_intermedius_r", "femur_r"].map((id) => cellOf(m, id));
    Object.defineProperty(hits, "full", { get: () => under.find((cell) => !v.hidden.has(cell)) ?? null });
    expect(v.chosen()).toEqual([]); // the pointer is not on the stage
    on.pointermove({ pointerId: 1, pointerType: "mouse", clientX: 30, clientY: 40 });
    for (const [i, cell] of under.entries()) {
      expect(v.chosen()).toEqual([cell]);
      v.hide(v.chosen());
      expect(v.hidden.size).toBe(i + 1);
    }
    expect(v.chosen()).toEqual([]); // the background
    v.showAll();
    v.setHighlight([chest, belly]);
    expect(v.chosen()).toEqual([chest, belly]);
    v.setHighlight([]);
    on.pointerleave({});
    expect(v.chosen()).toEqual([]);
  });

  it("remembers a picture without perspective", () => {
    const stored = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (key: string) => stored.get(key) ?? null,
      setItem: (key: string, value: string) => void stored.set(key, value),
    });
    const { v, view } = viewer(m);
    expect(view.lens().parallel).toBe(false);
    v.setParallel(true);
    expect([view.lens().parallel, v.parallel, viewer(m).view.lens().parallel]).toEqual([true, true, true]);
  });
});
