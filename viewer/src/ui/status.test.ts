import { describe, expect, it } from "vitest";
import { type Seen, news } from "./status";

const base: Seen = {
  body: "male",
  coming: null,
  pose: "stand",
  clip: null,
  playing: false,
  otherSide: false,
  loading: null,
  failed: { poses: {}, clips: {} },
  awaited: null,
  missing: {},
  highlight: 0,
  hidden: 0,
  mode: "normal",
  resets: 0,
  file: null,
};
const said = (was: Partial<Seen>, now: Partial<Seen>, lang: "en" | "de" = "en") =>
  news(lang, { ...base, ...was }, { ...base, ...now }).map(([, text]) => text);

describe("what the status region says", () => {
  it("names the pose or clip shown, and whether a clip plays", () => {
    expect(said({}, { pose: "plank" })).toEqual(["Pose: Plank"]);
    expect(said({}, { pose: "library/one.json/arm_reach" })).toEqual(["Pose: Arm reach"]);
    expect(said({}, { pose: null, clip: "squat", playing: true })).toEqual(["Clip: Squat. Playing"]);
    expect(said({ pose: null, clip: "squat", playing: true }, { pose: null, clip: "squat", playing: false })).toEqual([
      "Paused",
    ]);
    expect(said({}, { pose: "plank" }, "de")).toEqual(["Pose: Plank"]);
    expect(said({}, { pose: null, clip: "squat", playing: false }, "de")).toEqual(["Clip: Kniebeuge"]);
  });

  it("says nothing where nothing it follows changed", () => {
    expect(said({}, {})).toEqual([]);
    expect(said({}, { pose: null })).toEqual([]); // an own pose taken over
  });

  it("says when the other side is shown and when it no longer is, as opening Joints ends it", () => {
    expect(said({}, { otherSide: true })).toEqual(["Other side on"]);
    expect(said({ otherSide: true }, { otherSide: false, pose: null })).toEqual(["Other side off"]);
  });

  it("says when a wait starts and what cannot be shown, with the reason", () => {
    expect(said({}, { loading: "library/one.json/arm_reach_raise" })).toEqual(["Loading Arm reach raise"]);
    expect(said({}, { failed: { poses: { "library/a.json/low": "base 'x' does not exist" }, clips: {} } })).toEqual([
      "Low cannot be shown: base 'x' does not exist",
    ]);
  });

  it("names the body waited for and the one that came, of whose own file and failures nothing is new", () => {
    expect(said({}, { coming: "female" })).toEqual(["Loading Female figure"]);
    expect(said({ coming: "female" }, { body: "female" }, "de")).toEqual(["Weibliche Figur"]);
    const left = { file: "mine.json", failed: { poses: { "file/low": "base 'x' does not exist" }, clips: {} } };
    expect(said(left, { body: "female" })).toEqual(["Female figure"]);
    expect(said({ body: "female" }, { ...left, highlight: 1 })).toEqual(["Male figure", "1 highlighted"]);
  });

  it("says what is out of sight, and that all is back", () => {
    expect(said({}, { hidden: 2 })).toEqual(["2 hidden"]);
    expect(said({ highlight: 1 }, { highlight: 1, mode: "isolate" })).toEqual(["View mode: Isolate"]);
    expect(said({ hidden: 2, mode: "isolate" }, { mode: "xray" }, "de")).toEqual([
      "Nichts ausgeblendet",
      "Darstellung: Röntgen",
    ]);
    expect(said({ highlight: 1, hidden: 2, mode: "isolate", otherSide: true }, { resets: 1 })).toEqual(["All reset"]);
  });

  it("names a part of the figure that is waited for, says when it is there, and why one cannot be loaded", () => {
    const coming = { missing: { lite: { share: 0.2, problem: "" } } };
    expect(said(coming, { ...coming, awaited: "lite" })).toEqual(["Loading Lighter model"]);
    expect(said({ ...coming, awaited: "lite" }, {}, "de")).toEqual(["Leichteres Modell"]);
    expect(said({ ...coming, awaited: "lite" }, coming)).toEqual([]); // the wait was stopped
    const failed = { missing: { lite: { share: 0, problem: "no way there" } } };
    expect(said(coming, failed)).toEqual(["Lighter model cannot be shown: no way there"]);
    expect(said(failed, failed)).toEqual([]);
    expect(said({}, { ...failed, body: "female" })).toEqual(["Female figure"]); // her own, from before
  });

  it("counts what is highlighted, and names the file opened or closed", () => {
    expect(said({}, { highlight: 3 })).toEqual(["3 highlighted"]);
    expect(said({ highlight: 3 }, { highlight: 0 })).toEqual(["Nothing highlighted"]);
    expect(said({}, { file: "mine.json" })).toEqual(["Opened mine.json"]);
    expect(said({ file: "mine.json" }, { file: null }, "de")).toEqual(["Datei geschlossen"]);
  });
});
