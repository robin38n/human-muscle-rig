import { describe, expect, it } from "vitest";
import { ABOUT, type DebugState, formatState, poseSpec, summarize, tidyAngles } from "./debug";
import { TABLES, t } from "./i18n";

describe("debug state", () => {
  it("keeps angles to 0.01° and drops zero ones", () => {
    expect(tidyAngles({ a: { x: 1.23456, y: 0.001 }, b: { z: 0 } })).toEqual({ a: { x: 1.23 } });
  });

  it("formats as JSON that parses back, with short arrays on one line", () => {
    const state: DebugState = {
      about: ABOUT,
      model: { name: "m", version: "1", file: "m.glb" },
      viewport: [800, 600],
      camera: { type: "perspective", position: [1.0000001, 2, 3], target: [0, 0.88, 0], fov: 35 },
      view: { azimuth: 15.5, elevation: 4, center: [0, 1, 0], height: 2 },
      mode: "xray",
      opacity: 0.22,
      layers: { muscles: true, bones: false },
      highlight: ["femur_r"],
      pose: null,
      clip: null,
      angles: { upper_arm_r: { flexion: 30.5, abduction: 10 } },
      rootTranslation: [0, 0.07, 0],
      marks: [],
    };
    const text = formatState(state);
    expect(JSON.parse(text).camera.position[0]).toBe(1);
    expect(text).toContain('"position": [1, 2, 3]');
    expect(text).toContain('"upper_arm_r": {"flexion": 30.5, "abduction": 10}');
  });

  it("writes a pose in the form of rig/motion.yaml", () => {
    expect(poseSpec("my_pose", { thigh_r: { flexion: 45.004 }, root: { rotation: 0 } })).toBe(
      "  my_pose:\n    thigh_r: {flexion: 45}\n",
    );
  });

  it("sums up a state for the preview", () => {
    const own: DebugState = {
      about: ABOUT,
      model: { name: "m", version: "1", file: "m.glb" },
      viewport: [800, 600],
      camera: { type: "perspective", position: [0, 1, 4], target: [0, 1, 0], fov: 35 },
      view: { azimuth: 0, elevation: 0, center: [0, 1, 0], height: 2.5 },
      mode: "normal",
      opacity: 0.22,
      layers: { muscles: true, bones: false, shell: false },
      highlight: [],
      pose: null,
      clip: null,
      angles: { upper_arm_r: { flexion: 30.5, abduction: 10 } },
      rootTranslation: [0, 0, 0],
      marks: [],
    };
    expect(summarize(own)).toEqual({
      hiddenLayers: ["bones", "shell"],
      shows: "own",
      camera: { azimuth: 0, elevation: 0, distance: 4 },
      angles: [{ joint: "upper_arm_r", values: "flexion 30.5°, abduction 10°" }],
    });
    expect(summarize({ ...own, pose: "stand" }).shows).toBe("pose");
    expect(summarize({ ...own, pose: "stand", clip: { name: "crunch", time: 1 } }).shows).toBe("clip");
  });
});

describe("texts", () => {
  it("fills in the named values and leaves unknown ones as they are", () => {
    expect(t("en", "andMore", { n: 3 })).toBe("and 3 more");
    expect(t("de", "andMore", {})).toBe("und {n} weitere");
  });

  it("names the same values in both languages", () => {
    const names = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
    for (const [key, [en, de]] of Object.entries(TABLES.UI)) expect(names(de), key).toEqual(names(en));
  });

  it("has English and German for every entry", () => {
    for (const [table, entries] of Object.entries(TABLES)) {
      for (const [key, [en, de]] of Object.entries(entries)) {
        expect(en, `${table}.${key}`).not.toBe("");
        expect(de, `${table}.${key}`).not.toBe("");
      }
    }
  });
});
