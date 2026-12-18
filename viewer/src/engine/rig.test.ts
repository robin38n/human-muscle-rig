import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Meta } from "./meta";
import { Rig, fromRotations } from "./rig";
import { drag, gripOf, handlePoint, handles, setGrip } from "./solver";

// The built model's metadata (run the pipeline first); the tests skip without it.
const path = new URL("../../../unreleased/dist/human-muscle-rig.json", import.meta.url);
const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

const deg = (rad: number) => (rad * 180) / Math.PI;
const misfit = (a: THREE.Quaternion, b: THREE.Quaternion) => 1 - Math.abs(a.dot(b));

describe.skipIf(!meta)("rig on the built model", () => {
  if (!meta) return;
  const rig = new Rig(meta);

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

  it("swings a raised arm about the trunk's vertical with `horizontal`, behind the body and across the chest", () => {
    const direction = (angles: Record<string, number>) => {
      const p = rig.world(rig.solve({ upper_arm_r: angles })).position;
      return p[rig.index.get("forearm_r")!].clone().sub(p[rig.index.get("upper_arm_r")!]).normalize();
    };
    const azimuth = (v: THREE.Vector3) => deg(Math.atan2(v.z, -v.x)); // 0 out to the side, positive forward
    const side = direction({ abduction: 80 });
    for (const h of [-40, 45]) {
      const swung = direction({ abduction: 80, horizontal: h });
      expect(swung.y).toBeCloseTo(side.y, 9); // as high as before
      expect(azimuth(swung) - azimuth(side)).toBeCloseTo(h, 6);
    }
    expect(direction({ abduction: 80, horizontal: -40 }).z).toBeLessThan(-0.6); // behind the plane of the shoulders
  });

  it("reads an arm back with `horizontal` 0 where the other three rotations give it exactly", () => {
    const arm = rig.index.get("upper_arm_r")!;
    const inside = (angles: Record<string, number>) =>
      Object.entries(angles).every(([dof, v]) => v >= rig.limit(arm, dof)[0] && v <= rig.limit(arm, dof)[1]);
    const plain = rig.decompose(arm, rig.compose(arm, { flexion: 40, abduction: 30, rotation: 20 }));
    expect(plain.horizontal).toBe(0);
    expect(plain.flexion).toBeCloseTo(40, 6);
    expect(plain.abduction).toBeCloseTo(30, 6);
    expect(plain.rotation).toBeCloseTo(20, 6);
    // out to the side and 40 back, forearm up: flexion, abduction and rotation reach it as well
    const back = rig.compose(arm, { abduction: 80, horizontal: -40, rotation: 85 });
    const read = rig.decompose(arm, back);
    expect(read.horizontal).toBe(0);
    expect(inside(read)).toBe(true);
    expect(misfit(rig.compose(arm, read), back)).toBeLessThan(1e-12);
    // raised to 110, 30 back and turned fully inward: within their limits the three cannot
    const inward = rig.compose(arm, { abduction: 110, horizontal: -30, rotation: -90 });
    const turned = rig.decompose(arm, inward);
    expect(Math.abs(turned.horizontal)).toBeGreaterThan(1);
    expect(inside(turned)).toBe(true);
    expect(misfit(rig.compose(arm, turned), inward)).toBeLessThan(1e-12);
  });

  it("turns the shin about its own length: positive turns the foot outward on either side, the ankle stays", () => {
    const at = (side: string, angles: Record<string, number>) => {
      const p = rig.world(rig.solve({ [`shin_${side}`]: angles })).position;
      return { ankle: p[rig.index.get(`foot_${side}`)!], toes: p[rig.index.get(`toes_${side}`)!] };
    };
    for (const [side, out] of [
      ["r", -1],
      ["l", 1],
    ] as const) {
      for (const flexion of [0, 110]) {
        const plain = at(side, { flexion });
        const turned = at(side, { flexion, rotation: 20 });
        expect(turned.ankle.distanceTo(plain.ankle)).toBeLessThan(1e-6); // the axes are exported rounded
        if (!flexion) expect((turned.toes.x - plain.toes.x) * out).toBeGreaterThan(0.02);
      }
    }
    const right = at("r", { flexion: 110, rotation: -20 }).toes;
    expect(at("l", { flexion: 110, rotation: -20 }).toes.distanceTo(right.clone().setX(-right.x))).toBeLessThan(1e-6);
    // the in-between joint at the knee takes half of the whole turn
    const q = rig.solve({ shin_r: { flexion: 110, rotation: -20 } });
    const shin = q[rig.index.get("shin_r")!];
    expect(q[rig.index.get("shin_ease1_r")!].angleTo(new THREE.Quaternion())).toBeCloseTo(
      shin.angleTo(new THREE.Quaternion()) / 2,
      9,
    );
  });

  it("reads a shin back as its two angles, the rotation 0 where the knee only bends", () => {
    const shin = rig.index.get("shin_l")!;
    const read = rig.decompose(shin, rig.compose(shin, { flexion: 111, rotation: -20.2 }));
    expect(read.flexion).toBeCloseTo(111, 6);
    expect(read.rotation).toBeCloseTo(-20.2, 6);
    const bent = rig.decompose(shin, rig.compose(shin, { flexion: 90 }));
    expect(bent.flexion).toBeCloseTo(90, 6);
    expect(Math.abs(bent.rotation)).toBeLessThan(1e-6);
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
