import { describe, expect, it } from "vitest";
import type { DebugState } from "../debug";
import type { Model } from "../engine/model";
import { bone, cellOf, meta, rebuilt, stubBrowser, viewer } from "./harness";

stubBrowser();

describe.skipIf(!meta)("the debug state", () => {
  const m = meta!;
  const same = (figures: { full: Model; lite: Model }, name: string) =>
    bone(figures.full, name).angleTo(bone(figures.lite, name));

  describe("of the full and the lighter model", () => {
    it("records the model drawn", () => {
      const { v } = viewer(m);
      expect(v.state().variant).toBe("full");
      v.setVariant("lite");
      const state = JSON.parse(v.stateText()) as DebugState;
      expect(state.variant).toBe("lite");
      expect(state.model.file).toBe("lite.glb");
      expect(state.mode).toBe("normal");
    });

    it("rebuilds the model, the pose and the highlight on another viewer", () => {
      const first = viewer(m).v;
      first.setVariant("lite");
      first.setPose({ clip: "turn", time: 1.5 });
      first.setHighlight([cellOf(m, "gluteus_minimus_r"), cellOf(m, "sartorius_l")]);
      const state = JSON.parse(first.stateText()) as DebugState;

      const second = viewer(m).v;
      second.setMode("xray");
      second.setState(state);
      expect(second.figure.variant).toBe("lite");
      expect(second.mode).toBe("normal");
      expect(second.figure.clip).toBe("turn");
      expect(second.figure.time).toBe(1.5);
      expect(JSON.parse(second.stateText())).toEqual(rebuilt(state));
    });

    it("goes back to the full model, and leaves the model alone when it names none", () => {
      const { v } = viewer(m, "lite");
      v.setState({ highlight: ["sartorius_l"] }); // a part of a state: the model stays
      expect(v.figure.variant).toBe("lite");
      v.setState({ variant: "full", mode: "xray", opacity: 0.4 });
      expect(v.figure.variant).toBe("full");
      expect([v.mode, v.opacity]).toEqual(["xray", 0.4]);
    });

    it("shows the solid view of a lighter state that asks for another mode", () => {
      const { v } = viewer(m);
      v.setState({ variant: "lite", mode: "xray" });
      expect([v.figure.variant, v.mode]).toEqual(["lite", "normal"]);
    });
  });

  describe("of the comparison of both models", () => {
    it("records the comparison, and rebuilds it with the pose and the highlight", () => {
      const first = viewer(m).v;
      first.setCompare(true);
      first.setPose({ clip: "turn", time: 1.5 });
      first.setHighlight([cellOf(m, "sartorius_l")]);
      const state = JSON.parse(first.stateText()) as DebugState;
      expect([state.compare, state.variant, state.mode]).toEqual([true, "full", "normal"]);

      const { v: second, figures } = viewer(m, "lite");
      second.setState(state);
      expect([second.compare, second.figure.variant]).toEqual([true, "full"]);
      expect(figures.full.scene.visible && figures.lite.scene.visible).toBe(true);
      expect(same(figures, "spine_01")).toBeLessThan(1e-3);
      expect(JSON.parse(second.stateText())).toEqual(rebuilt(state));
    });

    it("ends the comparison where a state names one model, and leaves it alone where it names none", () => {
      const { v } = viewer(m);
      v.setCompare(true);
      v.setState({ highlight: ["sartorius_l"] }); // a part of a state: the display stays
      expect(v.compare).toBe(true);
      v.setState({ variant: "lite" }); // a state from before the comparison
      expect([v.compare, v.figure.variant]).toEqual([false, "lite"]);
      v.setState({ compare: true });
      expect([v.compare, v.figure.variant]).toEqual([true, "full"]);
      v.setState({ compare: false });
      expect([v.compare, v.figure.variant]).toEqual([false, "full"]);
    });

    it("shows the solid view of a state that asks for another mode, as the comparison does", () => {
      const { v } = viewer(m);
      v.setState({ compare: true, mode: "xray" });
      expect([v.compare, v.mode]).toEqual([true, "normal"]);
    });
  });
});
