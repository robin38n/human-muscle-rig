import { describe, expect, it } from "vitest";
import { meta } from "../engine/built";
import { Holds } from "../engine/holds";
import { type Angles, Rig } from "../engine/rig";
import { handles } from "../engine/solver";
import { breachText } from "../i18n";
import { OwnPose } from "./own.svelte";

describe.skipIf(!meta?.jointRules)("the own pose within what a body can take", () => {
  if (!meta?.jointRules) return;
  const rig = new Rig(meta);
  const none = () => {
    throw new Error("no hold rests on the skin here");
  };
  const posed = (angles: Angles) => {
    const own = new OwnPose(rig, meta!, new Holds(meta!, rig, none), { show() {}, lowest: () => 0, record() {} });
    own.start(angles, [0, 0, 0]);
    return own;
  };

  it("lets a slider go as far as the others leave it, and says so", () => {
    const own = posed({});
    expect(own.room("thigh_r", "flexion")[1]).toBeCloseTo(140, 2); // the knee straight
    own.setAngle("thigh_r", "flexion", 150);
    expect(own.angles!.thigh_r.flexion).toBeCloseTo(140, 1);
    own.setAngle("shin_r", "flexion", 40);
    own.setAngle("thigh_r", "flexion", 144);
    expect(own.angles!.thigh_r.flexion).toBe(144);
    expect(own.outside).toEqual([]);
  });

  it("turns a raised arm as a body does while its slider moves, and back with it", () => {
    const own = posed({});
    expect(own.room("upper_arm_r", "abduction")[1]).toBeCloseTo(170, 2);
    own.setAngle("upper_arm_r", "abduction", 90);
    expect(own.angles!.upper_arm_r.rotation).toBe(0);
    own.setAngle("upper_arm_r", "abduction", 165);
    expect(own.angles!.upper_arm_r.abduction).toBe(165);
    expect(own.angles!.upper_arm_r.rotation).toBeGreaterThan(70); // out, from the side
    own.setAngle("upper_arm_l", "flexion", 180);
    expect(own.angles!.upper_arm_l.rotation).toBeLessThan(-20); // in, from the front
    expect(own.outside).toEqual([]);
    own.setAngle("upper_arm_r", "abduction", 0);
    own.resetAngles([{ joint: "upper_arm_l", dof: "flexion" }]);
    expect(own.angles!.upper_arm_r.rotation).toBe(0);
    expect(own.angles!.upper_arm_l.rotation).toBe(0);
  });

  it("leaves on top what was turned by hand", () => {
    const own = posed({});
    own.setAngle("upper_arm_r", "flexion", 150);
    const itself = own.angles!.upper_arm_r.rotation;
    own.setAngle("upper_arm_r", "rotation", itself + 15);
    expect(own.angles!.upper_arm_r.rotation).toBe(itself + 15);
    own.setAngle("upper_arm_r", "flexion", 0);
    expect(own.angles!.upper_arm_r.rotation).toBe(15);
  });

  it("closes a hand no farther than the bent wrist lets it", () => {
    const own = posed({ hand_r: { flexion: 85 } });
    const wrist = handles(rig).find((h) => h.id === "wrist_r")!;
    own.setGrip(wrist, 1);
    expect(own.grip(wrist)).toBeGreaterThan(0.1);
    expect(own.grip(wrist)).toBeLessThan(0.4);
    expect(own.outside).toEqual([]);
  });

  it("names what a pose from elsewhere lies outside of, the farthest first, and lets it come back only", () => {
    const own = posed({ thigh_l: { flexion: -45 }, shin_l: { flexion: 150 } });
    expect(own.outside.map((b) => b.rule)).toEqual(["rectus_femoris", "hip_extension"]);
    expect(own.outside.map((b) => breachText("en", b))).toEqual([
      "Knee (left), Flexion: 62° too far, the hip is stretched back",
      "Hip (left), Flexion: 15° too far, the leg is not opened to the side",
    ]);
    expect(breachText("de", own.outside[1])).toBe(
      "Hüfte (links), Beugung: 15° zu weit, das Bein ist nicht zur Seite geöffnet",
    );
    own.setAngle("thigh_l", "flexion", -50);
    expect(own.angles!.thigh_l.flexion).toBeCloseTo(-45, 3);
    own.setAngle("thigh_l", "flexion", -10);
    own.setAngle("shin_l", "flexion", 120);
    expect(own.outside).toEqual([]);
  });

  it("names two parts that meet with their sides and how deep", () => {
    const own = posed({ upper_arm_l: { abduction: -30 } });
    const text = breachText(
      "en",
      own.outside.find((b) => b.rule === "contact" && b.of[1] === "forearm_l")!,
    );
    expect(text).toMatch(/^Forearm \(left\) and \w+: \d+ mm too deep in each other$/);
  });
});
