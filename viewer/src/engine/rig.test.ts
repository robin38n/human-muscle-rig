import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Meta } from "./meta";
import { Rig, fromRotations } from "./rig";
import { drag, gripOf, handlePoint, handles, setGrip } from "./solver";

// The built model's metadata (run the pipeline first); the tests skip without it.
const path = new URL("../../../dist/human-muscle-rig.json", import.meta.url);
const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

const deg = (rad: number) => (rad * 180) / Math.PI;
const misfit = (a: THREE.Quaternion, b: THREE.Quaternion) => 1 - Math.abs(a.dot(b));

describe.skipIf(!meta)("rig on the built model", () => {
  const rig = new Rig(meta!);

  it("turns every pose of the metadata into angles and back without change", () => {
    for (const [name, pose] of Object.entries(meta!.poses)) {
      const q = fromRotations(rig, pose.rotations);
      const back = rig.solve(rig.anglesOf(q));
      const worst = Math.max(...rig.joints.map((j) => misfit(back[j.index], q[j.index])));
      expect(worst, name).toBeLessThan(1e-9);
    }
  });

  it("turns the shoulder blade up with a raised arm and lets the collarbone follow", () => {
    const q = rig.solve({ upper_arm_r: { abduction: 150 } });
    const scapula = q[rig.index.get("scapula_r")!];
    const clavicle = q[rig.index.get("clavicle_r")!];
    expect(scapula.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.3);
    expect(clavicle.angleTo(new THREE.Quaternion())).toBeGreaterThan(0.05);
    // in-between joints take their share
    const ease = q[rig.index.get("upper_arm_ease1_r")!];
    expect(ease.angleTo(new THREE.Quaternion())).toBeCloseTo(
      q[rig.index.get("upper_arm_r")!].angleTo(new THREE.Quaternion()) / 3,
      3,
    );
  });

  it("turns the shoulder blade down with the arm behind the trunk", () => {
    // rhythm(60) - 2 * rhythm(60) = -(60 - 30) * 0.36 = -10.8 degrees, a little more as the bone hangs slightly tilted
    const upward = rig.joints[rig.index.get("scapula_r")!].dof.find(([name]) => name === "upward")![1];
    const turned = (angles: Record<string, number>) => {
      const s = rig.solve({ upper_arm_r: angles })[rig.index.get("scapula_r")!];
      return 2 * deg(Math.atan2(upward.x * s.x + upward.y * s.y + upward.z * s.z, s.w));
    };
    expect(turned({ flexion: -60 })).toBeGreaterThan(-12);
    expect(turned({ flexion: -60 })).toBeLessThan(-10);
    expect(turned({ flexion: 60 })).toBeGreaterThan(10); // the same lift in front turns it up
    expect(turned({ flexion: -20 })).toBeCloseTo(0, 6); // less than 30 degrees behind: unchanged
  });

  it("finds joint positions that match the rest pose", () => {
    const world = rig.world(rig.solve({}));
    for (const j of rig.joints) expect(world.position[j.index].distanceTo(j.position)).toBeLessThan(1e-9);
  });

  it("drags a hand to a reachable point and keeps every rotation in range", () => {
    const wrist = handles(rig).find((h) => h.id === "wrist_r")!;
    const start = rig.world(rig.solve({}));
    const target = handlePoint(rig, start, wrist).add(new THREE.Vector3(0, 0.35, 0.25));
    const angles = drag(rig, {}, [0, 0, 0], wrist, target, 40);
    const reached = handlePoint(rig, rig.world(rig.solve(angles)), wrist);
    expect(reached.distanceTo(target)).toBeLessThan(0.01);
    for (const [joint, a] of Object.entries(angles)) {
      for (const [dof, v] of Object.entries(a)) {
        const [lo, hi] = rig.limit(rig.index.get(joint)!, dof);
        expect(v, `${joint}.${dof}`).toBeGreaterThanOrEqual(lo);
        expect(v, `${joint}.${dof}`).toBeLessThanOrEqual(hi);
      }
    }
  });

  it("stops at the limit when the target is out of reach", () => {
    const knee = handles(rig).find((h) => h.id === "knee_r")!;
    const far = new THREE.Vector3(0, 5, 3);
    const angles = drag(rig, {}, [0, 0, 0], knee, far, 60);
    const [, hi] = rig.limit(rig.index.get("thigh_r")!, "flexion");
    expect(angles.thigh_r.flexion).toBeLessThanOrEqual(hi);
  });

  it("closes and reads back the grip", () => {
    const wrist = handles(rig).find((h) => h.id === "wrist_l")!;
    expect(wrist.grip.length).toBeGreaterThan(0);
    expect(gripOf(rig, setGrip(rig, {}, wrist.grip, 0.6), wrist.grip)).toBeCloseTo(0.6, 6);
  });
});
