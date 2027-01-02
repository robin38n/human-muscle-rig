import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import type { FigureParts, Later } from "./figure.svelte";
import { loadFigure } from "./loading";
import { FEMALE, MALE, bone, examples, figureParts, meta, stubBrowser, surfaces, viewer } from "./harness";

stubBrowser();

describe.skipIf(!meta)("a part of the figure that is on its way", () => {
  if (!meta) return;
  const m = meta;
  const dist = new URL("../../../unreleased/dist/", import.meta.url);
  type Joins = NonNullable<NonNullable<FigureParts["later"]>[Later]>;

  function held(join: Joins = async () => {}) {
    const asked: { end: (error?: Error) => void; progress: (share: number) => void }[] = [];
    const later: Joins = (figure, progress) =>
      new Promise<void>((done, fail) => {
        const end = (error?: Error) => (error ? fail(error) : void join(figure, progress).then(done));
        asked.push({ end, progress });
      });
    return { later, asked };
  }
  const settled = () => new Promise((done) => setTimeout(done));

  function lite() {
    const { later, asked } = held(async (figure) => figure.addLite(w.figures.lite));
    const w = viewer(m, "full", undefined, { later: { lite: later } });
    return { ...w, asked };
  }

  it("shows the model chosen as soon as it is there, in the pose shown by then", async () => {
    const { v, figures, asked, on } = lite();
    expect([v.figure.hasLite, v.figure.missing.lite]).toEqual([true, { share: 0, problem: "" }]);
    v.setVariant("lite");
    expect([v.comingModel, Object.keys(v.wanted), v.figure.variant, on()]).toEqual([{ variant: "lite", compare: false }, ["lite"], "full", ["full"]]); // prettier-ignore
    asked[0].progress(0.4);
    expect(v.figure.missing.lite!.share).toBe(0.4);
    v.selectPose("plank");
    asked[0].end();
    await settled();
    expect([v.comingModel, v.wanted, v.figure.missing, v.figure.variant, on()]).toEqual([
      null,
      {},
      {},
      "lite",
      ["lite"],
    ]);
    const [own, other] = [figures.lite, figures.full].map((figure) => bone(figure, "thigh_r").clone().normalize());
    expect(own.angleTo(other)).toBeLessThan(1e-3);
    v.setCompare(true);
    expect(on()).toEqual(["full", "lite"]);
  });

  it("is there when a state that shows it is set up", async () => {
    const { v, asked } = lite();
    let shown = false;
    const setUp = v.setState({ variant: "lite", pose: "plank" }).then(() => (shown = true));
    await settled();
    expect([shown, v.figure.variant, v.figure.pose]).toEqual([false, "full", "plank"]);
    asked[0].end();
    await setUp;
    expect(v.figure.variant).toBe("lite");
  });

  it("is waited for no more once something else is chosen, or the wait is stopped", async () => {
    const { v, asked } = lite();
    v.setVariant("lite");
    v.setVariant("full");
    expect([v.comingModel, v.wanted]).toEqual([null, {}]);
    v.setCompare(true);
    v.cancelLoad();
    expect([v.comingModel, v.wanted]).toEqual([null, {}]);
    v.setCompare(true);
    void v.setCompareBodies(true).catch(() => {});
    expect(v.comingModel).toEqual({ variant: "full", compare: true });
    v.cancelLoad();
    asked[0].end();
    await settled();
    expect([v.figure.variant, v.compare, asked.length, v.figure.missing]).toEqual(["full", false, 1, {}]);
  });

  it("says why it cannot be loaded, takes the choice back, and is tried again when it is chosen again", async () => {
    const { v, asked, on } = lite();
    void v.figure.complete();
    v.setVariant("lite");
    asked[0].end(new Error("no way there"));
    await settled();
    expect([v.figure.missing.lite!.problem, v.comingModel, v.wanted, on()]).toEqual([
      "no way there",
      null,
      {},
      ["full"],
    ]);
    v.selectPose("plank");
    expect(v.figure.pose).toBe("plank");
    v.setVariant("lite");
    expect(v.figure.missing.lite!.problem).toBe("");
    asked[1].end();
    await settled();
    expect([v.figure.missing, on()]).toEqual([{}, ["lite"]]);
  });

  it("hears nothing more of a try that failed, whose files may still arrive", async () => {
    const { v, asked, on } = lite();
    void v.figure.complete();
    asked[0].end(new Error("no way there"));
    await settled();
    asked[0].progress(0.5);
    expect(v.figure.missing.lite).toEqual({ share: 0, problem: "no way there" });
    v.setVariant("lite");
    asked[1].end();
    await settled();
    asked[0].progress(1);
    expect([v.figure.missing, on()]).toEqual([{}, ["lite"]]);
  });

  it.skipIf(!m.face)(
    "leaves the smooth head on until the face is there, and gives it back where that cannot come",
    async () => {
      const { later, asked } = held();
      const { v, figures } = viewer(m, "full", undefined, { later: { face: later } });
      const face = () => figures.full.layers.face_muscles.mesh.visible;
      v.setHead("face");
      expect([v.head, v.figure.head, face()]).toEqual(["face", "plain", false]);
      asked[0].end(new Error("no way there"));
      await settled();
      expect([v.head, v.figure.head, face()]).toEqual(["plain", "plain", false]);
      v.setHead("face");
      asked[1].end();
      await settled();
      expect([v.head, v.figure.head, face()]).toEqual(["face", "face", true]);
    },
  );

  it("is all that the tools wait for, whether it comes or not", async () => {
    const [some, none] = [held(), held()];
    const { v } = viewer(m, "full", undefined, { later: { face: some.later, library: none.later } });
    const whole = vi.fn();
    void v.figure.complete().then(whole);
    some.asked[0].end();
    await settled();
    expect(whole).not.toHaveBeenCalled();
    none.asked[0].end(new Error("no way there"));
    await settled();
    expect([whole.mock.calls.length, v.figure.missing]).toEqual([
      1,
      { library: { share: 0, problem: "no way there" } },
    ]);
  });

  it("comes with another body where the view shown takes it", async () => {
    const [lighter, library] = [held(async (figure) => figure.addLite(hers.figures.lite)), held()];
    const hers = figureParts(m, "full", undefined, {
      body: FEMALE,
      later: { lite: lighter.later, library: library.later },
    });
    const { v } = viewer(m, "full", undefined, {
      body: MALE,
      bodies: [MALE, FEMALE],
      openOther: async () => hers.parts,
    });
    v.setVariant("lite");
    const change = v.setBody("female");
    await settled();
    library.asked[0].end();
    await settled();
    expect([v.coming, v.figure.body]).toEqual(["female", "male"]);
    lighter.asked[0].end();
    await change;
    expect([v.coming, v.figure.body, v.figure.variant]).toEqual([null, "female", "lite"]);
  });

  it("keeps no body away as its library cannot be loaded, which is tried again with each change to it", async () => {
    const library = held();
    const hers = figureParts(m, "full", undefined, { body: FEMALE, later: { library: library.later } });
    const { v } = viewer(m, "full", undefined, {
      body: MALE,
      bodies: [MALE, FEMALE],
      openOther: async () => hers.parts,
    });
    const change = v.setBody("female");
    await settled();
    library.asked[0].end(new Error("no way there"));
    await change;
    expect([v.figure.body, v.figure.missing.library!.problem]).toEqual(["female", "no way there"]);
    await v.setBody("male");
    const again = v.setBody("female");
    await settled();
    library.asked[1].end();
    await again;
    expect([v.figure.body, v.figure.missing]).toEqual(["female", {}]);
  });

  it("does not start without the examples its metadata names", async () => {
    const there = { [MALE.metadata]: Response.json({ ...m, setups: {} }), [m.files.motion!]: new Response(null, { status: 404 }) }; // prettier-ignore
    const never = new Promise<Response>(() => {});
    vi.stubGlobal("fetch", async (url: string) => there[url.split("/").at(-1)!] ?? never);
    await expect(loadFigure("http://rig/", "http://rig/library/", MALE)).rejects.toThrow("404");
  });

  it.skipIf(!m.face)("is each file beside the figure's own, whichever of that is loaded", async () => {
    vi.stubGlobal("self", globalThis);
    vi.stubGlobal("createImageBitmap", async () => ({ width: 1, height: 1, close() {} }));
    const { fetch } = globalThis;
    const bare = { ...m, setups: {} };
    const read = async (name: string) =>
      name === MALE.metadata ? Response.json(bare) : new Response(readFileSync(new URL(name, dist)));
    vi.stubGlobal("fetch", (url: string) => (url.startsWith("http") ? read(url.split("/").at(-1)!) : fetch(url)));
    const { later } = await loadFigure("http://rig/", "http://rig/library/", MALE, m.files.glb);
    expect(Object.keys(later!)).toEqual(["library", "lite", "face"]);
  });

  describe.skipIf(!examples || !surfaces)("of the library", () => {
    const posed = { motion: examples!, surface: (name: string) => surfaces![name] };
    const crate = (at: number) => ({ props: [{ id: "top", kind: "box", at: [0, at, 0.6], size: [0.4, 0.4, 0.4] }] });
    const text = (name: string, at: number) =>
      JSON.stringify({ poses: { [name]: { angles: { spine_02: { flexion: 10 } } } }, setups: { crate: crate(at) } });

    it("adds its files one after the other, none in the place of what the open file has", async () => {
      const { v } = viewer(m, "full", undefined, posed);
      const { motion } = v.figure;
      motion.openFile(text("mine", 1), "mine.json");
      const mine = v.figure.setups.get("crate");
      const names = () => motion.origins.map((o) => [o.id, ...o.poses].slice(0, 2).join());
      const shelve = (name: string, text: string) => motion.shelve(motion.read({ name, text }));
      shelve("a.json", text("arch", 2));
      expect(names().slice(0, 2)).toEqual(["file,file/mine", "library/a.json,library/a.json/arch"]);
      shelve("b.json", text("bow", 3));
      expect(names()[2]).toBe("library/b.json,library/b.json/bow");
      expect(v.figure.setups.get("crate")).toBe(mine);
      motion.closeFile();
      expect(v.figure.setups.get("crate")).not.toBe(mine);
      expect(motion.props("crate")[0].at[1]).toBe(2);
    });
  });

  it("gives the lighter model the clips that were placed before it came", async () => {
    const { v, figures, asked } = lite();
    figures.lite.clips.delete("turn");
    void v.selectClip("turn");
    v.scrub(1);
    v.setVariant("lite");
    asked[0].end();
    await settled();
    expect([v.figure.clip, v.figure.time, figures.lite.clips.has("turn")]).toEqual(["turn", 1, true]);
  });
});
