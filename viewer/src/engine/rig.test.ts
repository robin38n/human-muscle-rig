import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { meta } from "./built";
import type { Meta, Quat } from "./meta";
import { Rig, fromRotations } from "./rig";
import { drag, handlePoint, handles } from "./solver";

const deg = (rad: number) => (rad * 180) / Math.PI;
const misfit = (a: THREE.Quaternion, b: THREE.Quaternion) => 1 - Math.abs(a.dot(b));
const ROUNDED = 1e-4;

it("uses the fourth axis when the last three oblique axes cannot produce the turn", () => {
  const dof = { horizontal: [0, 1, 0], flexion: [1, 0, 0], abduction: [0, 0, 1], rotation: [0, 0.6, 0.8] };
  const rig = new Rig({ joints: [{ name: "arm", parent: null, position: [0, 0, 0], dof }] } as unknown as Meta);
  const target = rig.compose(0, { horizontal: 70 });
  const read = rig.decompose(0, target);
  expect(read.horizontal).toBeGreaterThan(0);
  expect(read.horizontal).toBeLessThan(70);
  expect(misfit(rig.compose(0, read), target)).toBeLessThan(1e-12);
});

it("reads a joint with one axis back within its range, also past half a turn from rest", () => {
  const limits = { supination: { limit: [-190, 10], easy: [-170, 0] } };
  const dof = { supination: [0, 1, 0] };
  const rig = new Rig({
    joints: [{ name: "radius", parent: null, position: [0, 0, 0], dof, limits }],
  } as unknown as Meta);
  for (const supination of [-190, -180, -90, 0, 10]) {
    expect(rig.decompose(0, rig.compose(0, { supination })).supination).toBeCloseTo(supination, 9);
  }
});

describe("a joint that turns about two axes", () => {
  const dof = { flexion: [1, 0, 0], deviation: [0.1, -0.3, 0.95] };
  const rig = new Rig({ joints: [{ name: "hand", parent: null, position: [0, 0, 0], dof }] } as unknown as Meta);

  it("has its two angles read back from the turn they make", () => {
    for (const [flexion, deviation] of [
      [0, 0],
      [70, -25],
      [-160, 130],
    ]) {
      const { x, y, z, w } = rig.compose(0, { flexion, deviation });
      for (const turn of [new THREE.Quaternion(x, y, z, w), new THREE.Quaternion(-x, -y, -z, -w)]) {
        const read = rig.decompose(0, turn);
        expect(read.flexion).toBeCloseTo(flexion, 9);
        expect(read.deviation).toBeCloseTo(deviation, 9);
      }
    }
  });

  it("comes as near as two angles can to a turn that no two make", () => {
    for (const target of [
      new THREE.Quaternion(0.1, 0.3, -0.2, 0.9).normalize(),
      new THREE.Quaternion(0.5, -0.4, 0.1, 0.2).normalize(),
      new THREE.Quaternion(-0.3, 0.6, 0.7, -0.1).normalize(),
    ]) {
      const off = misfit(rig.compose(0, rig.decompose(0, target)), target);
      expect(off).toBeGreaterThan(1e-4);
      let least = Infinity;
      for (let flexion = -180; flexion < 180; flexion += 4)
        for (let deviation = -180; deviation < 180; deviation += 4)
          least = Math.min(least, misfit(rig.compose(0, { flexion, deviation }), target));
      expect(least).toBeGreaterThanOrEqual(off);
    }
  });
});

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

  const turned = (rotation: THREE.Quaternion) => deg(rotation.angleTo(new THREE.Quaternion()));

  it("turns collarbone and shoulder blade with a raised arm, which keeps the direction it was given", () => {
    const arm = rig.index.get("upper_arm_r")!;
    const given = { flexion: 120, rotation: 20 };
    const blades: Record<string, number>[] = [{}, { elevation: 10, protraction: -8 }];
    for (const blade of blades) {
      const q = rig.solve({ upper_arm_r: given, scapula_r: blade });
      const { rotation } = rig.world(q);
      expect(turned(rotation[rig.index.get("scapula_r")!])).toBeGreaterThan(20);
      expect(turned(rotation[rig.index.get("clavicle_r")!])).toBeGreaterThan(10);
      expect(misfit(rotation[arm], rig.compose(arm, given))).toBeLessThan(1e-12);
      expect(turned(q[rig.index.get("upper_arm_ease1_r")!])).toBeCloseTo(turned(q[arm]) / 3, 3);
    }
  });

  it("turns the blade back on a collarbone that a pose turns up, so that the shoulder rises with the ribs in place", () => {
    const at = (angles: Record<string, Record<string, number>>, joint: string) =>
      rig.world(rig.solve(angles)).position[rig.index.get(joint)!];
    const arm = { upper_arm_r: { flexion: 160, rotation: -60 } };
    const lifted = { ...arm, shoulder_r: { elevation: 20 } };
    const rise = at(lifted, "upper_arm_r").y - at(arm, "upper_arm_r").y;
    expect(rise).toBeGreaterThan(0.03);
    expect(rise).toBeLessThan(0.06);
    const q = [arm, lifted].map((angles) => rig.world(rig.solve(angles)).rotation[rig.index.get("scapula_r")!]);
    expect(deg(q[0].angleTo(q[1]))).toBeLessThan(5);
    expect(rig.anglesOf(rig.solve(lifted)).shoulder_r.elevation).toBeCloseTo(20, 6);
    expect(at(lifted, "upper_arm_l").toArray()).toEqual(at(arm, "upper_arm_l").toArray());
  });

  it("gives the joints that ride on a bone the orientation of the joint they keep", () => {
    const riders = rig.joints.filter((j) => j.keeps !== undefined);
    expect(riders.length).toBeGreaterThan(30);
    const { rotation } = rig.world(
      rig.solve({
        upper_arm_r: { flexion: 130, rotation: 30 },
        upper_arm_l: { abduction: 70, horizontal: -20 },
        scapula_r: { elevation: 12 },
        spine_03: { side_bend: 6 },
      }),
    );
    for (const j of riders) expect(misfit(rotation[j.index], rotation[j.keeps!]), j.name).toBeLessThan(1e-12);
  });

  it("leaves the joints that a rule alone turns out of the angles of a pose", () => {
    const read = rig.anglesOf(rig.solve({ upper_arm_r: { abduction: 100 }, scapula_r: { elevation: 9 } }));
    for (const j of rig.joints) if (j.driven) expect(read).not.toHaveProperty(j.name);
    expect(read.scapula_r.elevation).toBeCloseTo(9, 6);
    expect(read.upper_arm_r.abduction).toBeCloseTo(100, 6);
  });

  it.each(["upper_arm_r", "upper_arm_l"])(
    "reads the direction of %s from the arm rule even with an offset hinge",
    (name) => {
      const input = structuredClone(meta!);
      const arm = rig.index.get(name)!;
      const axis = rig.joints[arm].dof.find(([dof]) => dof === "rotation")![1].clone();
      const elbow = rig.child(arm);
      if (axis.dot(rig.joints[elbow].offset) < 0) axis.negate();
      input.jointRules!.arms[name].bone = axis.toArray();
      input.joints[elbow].position[2] += 0.01;
      const offset = new Rig(input);
      const rhythm = (rotation: number) => offset.rhythm(name, offset.compose(arm, { flexion: 70, rotation }));
      expect(rhythm(40)).toBeCloseTo(rhythm(0), 8);
    },
  );

  it("turns the shoulder blade down with the arm behind the trunk", () => {
    const arm = rig.index.get("upper_arm_r")!;
    const rhythm = (angles: Record<string, number>) => rig.rhythm("upper_arm_r", rig.compose(arm, angles));
    expect(rhythm({ flexion: -60 })).toBeGreaterThan(-12);
    expect(rhythm({ flexion: -60 })).toBeLessThan(-10);
    expect(rhythm({ flexion: 60 })).toBeGreaterThan(10);
    expect(rhythm({ flexion: -20 })).toBeCloseTo(0, 6);
    for (const { joint, dof, part } of rig.turned(arm)) {
      const axis = rig.joints[joint].dof.find(([name]) => name === dof)![1];
      const q = rig.solve({ upper_arm_r: { flexion: 60 } })[joint];
      const angle = 2 * deg(Math.atan2(axis.x * q.x + axis.y * q.y + axis.z * q.z, q.w));
      expect(angle).toBeCloseTo(part * rhythm({ flexion: 60 }), 4);
    }
  });

  it("swings a raised arm about the trunk's vertical with `horizontal`, behind the body and across the chest", () => {
    const direction = (angles: Record<string, number>) => {
      const p = rig.world(rig.solve({ upper_arm_r: angles })).position;
      return p[rig.index.get("forearm_r")!].clone().sub(p[rig.index.get("upper_arm_r")!]).normalize();
    };
    const azimuth = (v: THREE.Vector3) => deg(Math.atan2(v.z, -v.x));
    const side = direction({ abduction: 80 });
    for (const h of [-40, 45]) {
      const swung = direction({ abduction: 80, horizontal: h });
      expect(swung.y).toBeCloseTo(side.y, 9);
      expect(azimuth(swung) - azimuth(side)).toBeCloseTo(h, 6);
    }
    expect(direction({ abduction: 80, horizontal: -40 }).z).toBeLessThan(-0.6);
  });

  it("reads an arm back with `horizontal` 0 where the other three rotations give it exactly", () => {
    const arm = rig.index.get("upper_arm_r")!;
    const inside = (angles: Record<string, number>) =>
      Object.entries(angles).every(([dof, v]) => {
        const [low, high] = rig.limit(arm, dof);
        return v >= low - ROUNDED && v <= high + ROUNDED;
      });
    const plain = rig.decompose(arm, rig.compose(arm, { flexion: 40, abduction: 30, rotation: 20 }));
    expect(plain.horizontal).toBe(0);
    expect(plain.flexion).toBeCloseTo(40, 6);
    expect(plain.abduction).toBeCloseTo(30, 6);
    expect(plain.rotation).toBeCloseTo(20, 6);
    const back = rig.compose(arm, { abduction: 80, horizontal: -40, rotation: 85 });
    const read = rig.decompose(arm, back);
    expect(read.horizontal).toBe(0);
    expect(inside(read)).toBe(true);
    expect(misfit(rig.compose(arm, read), back)).toBeLessThan(1e-12);
    const inward = rig.compose(arm, { abduction: 110, horizontal: -30, rotation: -90 });
    const turned = rig.decompose(arm, inward);
    expect(Math.abs(turned.horizontal)).toBeGreaterThan(1);
    expect(inside(turned)).toBe(true);
    expect(misfit(rig.compose(arm, turned), inward)).toBeLessThan(1e-12);
  });

  it("reads a joint turned to the very ends of its ranges back within them", () => {
    for (const joint of rig.joints.filter((j) => j.dof.length > 2 && !j.driven)) {
      const turns = joint.dof.slice(-3).map(([name]) => ({ name, ends: rig.limit(joint.index, name) }));
      for (const corner of [0, 1, 2, 3, 4, 5, 6, 7]) {
        const given = Object.fromEntries(turns.map(({ name, ends }, k) => [name, ends[(corner >> k) & 1]]));
        for (const [name, v] of Object.entries(rig.decompose(joint.index, rig.compose(joint.index, given)))) {
          const [low, high] = rig.limit(joint.index, name);
          expect(v, `${joint.name}.${name} of ${JSON.stringify(given)}`).toBeGreaterThan(low - ROUNDED);
          expect(v, `${joint.name}.${name} of ${JSON.stringify(given)}`).toBeLessThan(high + ROUNDED);
        }
      }
    }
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
        expect(turned.ankle.distanceTo(plain.ankle)).toBeLessThan(1e-6);
        if (!flexion) expect((turned.toes.x - plain.toes.x) * out).toBeGreaterThan(0.02);
      }
    }
    const right = at("r", { flexion: 110, rotation: -20 }).toes;
    expect(at("l", { flexion: 110, rotation: -20 }).toes.distanceTo(right.clone().setX(-right.x))).toBeLessThan(1e-6);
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

  it("reads rotations rounded as the baked files round them back as the angles they were made of", () => {
    let seed = 1;
    const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (const joint of rig.joints.filter((j) => j.dof.length > 1 && !j.driven)) {
      for (let k = 0; k < 10; k++) {
        const given = Object.fromEntries(
          joint.dof.slice(joint.dof.length > 3 ? 1 : 0).map(([name]) => {
            const [low, high] = rig.limit(joint.index, name);
            return [name, Math.max(-60, low) + random() * (Math.min(60, high) - Math.max(-60, low))];
          }),
        );
        const q = rig.compose(joint.index, given);
        const rounded = new THREE.Quaternion(...(q.toArray().map((v) => +v.toFixed(7)) as Quat));
        const read = rig.decompose(joint.index, rounded);
        for (const [name, angle] of Object.entries(given))
          expect(read[name], `${joint.name}.${name}`).toBeCloseTo(angle, 2);
      }
    }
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
    const far = new THREE.Vector3(0, 5, 0.8);
    const angles = drag(rig, {}, [0, 0, 0], knee, far, 60);
    const [, hi] = rig.limit(rig.index.get("thigh_r")!, "flexion");
    expect(angles.thigh_r.flexion).toBe(hi);
  });
});
