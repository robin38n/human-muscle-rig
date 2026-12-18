import { describe, expect, it } from "vitest";
import { blocked, paneUses } from "./layout";

describe("the pane layout", () => {
  const of = (layout: "one" | "models" | "sexes", body: "male" | "female" = "male") =>
    paneUses(layout, "lite", body).map((u) => [u.figure, u.variant, u.own, u.name]);

  it("draws this body's figure in the model chosen, alone and unnamed", () => {
    expect(of("one")).toEqual([["this", "lite", true, null]]);
  });

  it("draws both models of this body, the full one first, each pane its own", () => {
    expect(of("models")).toEqual([
      ["this", "full", true, "modelFull"],
      ["this", "lite", true, "modelLite"],
    ]);
  });

  it("draws both bodies in the model chosen, the male one first; only this body's pane shows its handles", () => {
    expect(of("sexes")).toEqual([
      ["this", "lite", true, "sexMale"],
      ["other", "lite", false, "sexFemale"],
    ]);
    expect(of("sexes", "female").map(([figure, , own]) => [figure, own])).toEqual([
      ["other", false],
      ["this", true],
    ]);
  });

  it("shows one comparison at a time", () => {
    expect([blocked("one", "models"), blocked("models", "sexes"), blocked("sexes", "models")]).toEqual([false, true, true]); // prettier-ignore
    expect([blocked("models", "models"), blocked("sexes", "one")]).toEqual([false, false]);
  });
});
