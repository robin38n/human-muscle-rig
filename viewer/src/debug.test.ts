import { existsSync, readFileSync, readdirSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { ABOUT, type DebugState, formatState, nameOf, poseSpec, summarize, tidyAngles } from "./debug";
import type { SavedHold } from "./engine/holds";
import type { MotionFile, PropSpec, Vec3 } from "./engine/meta";
import { TABLES, clipName, poseName, t } from "./i18n";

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

  it("sets what an own pose keeps in the short form of rig/motion/: setup, hold and reach, then the joints", () => {
    const props: PropSpec[] = [
      { id: "wall", kind: "box", at: [0, 1.2, -0.55], size: [1, 2.4, 0.1] },
      { id: "bar", kind: "cylinder", at: [0, 2.3, 0], axis: "x", radius: 0.014, length: 1.2 },
      { id: "ring", kind: "ring", at: [0.3, 2.5, 0], strap: 0.9, radius: 0.12, tube: 0.015 },
    ];
    const floor = { kind: "plane" as const, prop: "floor", point: [0, 0, 0] as Vec3, normal: [0, 1, 0] as Vec3 };
    const hold: SavedHold = {
      back: { kind: "plane", prop: "wall", point: [0, 1.2, -0.5], normal: [0, 0, 1] },
      heel_r: floor,
      heel_l: floor,
      palm_r: { kind: "line", prop: "bar", point: [0, 2.3, 0], axis: [1, 0, 0] },
      palm_l: { kind: "point", prop: "bar", point: [0.15, 2.3, 0] },
      fist_r: { kind: "point", prop: "ring", point: [0.4, 1.3, -0.2], tilt: 15 },
      hand_r: { kind: "point", point: [0.3, 1, 0.2] }, // a pin kept at its place
    };
    const kept = { setup: "wall", hold, props, reach: ["thigh_r", "thigh_l"] };
    expect(poseSpec("my_pose", { thigh_r: { flexion: 45 } }, kept)).toBe(
      "  my_pose:\n    setup: wall\n" +
        "    hold: {back: {prop: wall, face: front}, heel: floor, palm_r: bar, palm_l: {prop: bar, at: 0.15}, " +
        "fist_r: {prop: ring, swing: [0.1, -0.2], tilt: 15}, hand_r: pin}\n" +
        "    reach: [thigh]\n    thigh_r: {flexion: 45}\n",
    );
    expect(poseSpec("on_floor", {}, { setup: null, hold: { heel_r: floor, heel_l: floor }, props: [] })).toBe(
      "  on_floor:\n    hold: {heel: floor}\n",
    );
    const feet = { heel_r: floor, ball_r: floor, heel_l: floor, ball_l: floor };
    const legs = (reach: string[]) => poseSpec("squat", {}, { setup: null, hold: feet, props: [], reach });
    expect(legs(["thigh_r", "thigh_l"])).toBe("  squat:\n    hold: {heel: floor, ball: floor}\n    reach: [thigh]\n");
    expect(legs(["thigh_l"])).toContain("    reach: [thigh_l]\n");
    expect(legs(["upper_arm_r", "thigh_r", "upper_arm_l", "thigh_l"])).toContain("    reach: [upper_arm, thigh]\n");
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
  it("names a pose or clip by its key as by its name, wherever it comes from", () => {
    expect(["plank", "file/plank", "library/a-2.json/plank", "examples/plank"].map(nameOf)).toEqual(
      Array(4).fill("plank"),
    );
    expect(poseName("de", "library/a.json/plank")).toBe(poseName("de", "plank"));
    expect(clipName("en", "making/push_up")).toBe(clipName("en", "push_up"));
  });

  it("fills in the named values and leaves unknown ones as they are", () => {
    expect(t("en", "andMore", { n: 3 })).toBe("and 3 more");
    expect(t("de", "andMore", {})).toBe("und {n} weitere");
  });

  it("names the same values in both languages", () => {
    const names = (text: string) => [...text.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort();
    for (const [key, [en, de]] of Object.entries(TABLES.UI)) expect(names(de), key).toEqual(names(en));
  });

  const missing = (table: Record<string, readonly string[]>, ids: string[]) =>
    ids.filter((id) => !table[id]?.[0] || !table[id][1]);
  it("names every pose and clip of the repository's motion files in both languages", () => {
    const folder = new URL("../../motion/", import.meta.url);
    const files = readdirSync(folder).filter((f) => f.endsWith(".json"));
    expect(files.length).toBeGreaterThan(0);
    for (const file of files) {
      const { poses, clips } = JSON.parse(readFileSync(new URL(file, folder), "utf8")) as MotionFile;
      const shown = Object.entries(poses!).filter(([, pose]) => !pose.step);
      expect(
        missing(
          TABLES.POSES,
          shown.map(([name]) => name),
        ),
        file,
      ).toEqual([]);
      expect(missing(TABLES.CLIPS, Object.keys(clips!)), file).toEqual([]);
    }
  });

  // the pipeline's metadata, if it has been built
  const built = new URL("../../unreleased/dist/human-muscle-rig.json", import.meta.url);
  const shipped = existsSync(built) ? JSON.parse(readFileSync(built, "utf8")) : null;
  it.skipIf(!shipped)("names every public pose and clip of the metadata in both languages", () => {
    expect(missing(TABLES.POSES, Object.keys(shipped.poses))).toEqual([]);
    expect(
      missing(
        TABLES.CLIPS,
        shipped.clips.map((c: { name: string }) => c.name),
      ),
    ).toEqual([]);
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
