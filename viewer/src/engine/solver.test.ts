import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { Together } from "./limits";
import type { Meta } from "./meta";
import { type Angles, Rig } from "./rig";
import { copyAngles, differs, drag, gripOf, handlePoint, handles, restore, setGrip } from "./solver";

// The reference of every reset in the Joints tab: the angles the editing started from.
describe("the way back to where the editing started", () => {
  const base = { hand_r: { flexion: 12.34, deviation: -5 }, radius_r: { supination: -75 } };
  const flexion = { joint: "hand_r", dof: "flexion" };
  const deviation = { joint: "hand_r", dof: "deviation" };
  const twist = { joint: "forearm_r", dof: "flexion" }; // not in the base: zero there

  it("tells a rotation that was changed from one that was not", () => {
    const now = { hand_r: { flexion: 40, deviation: -5 }, radius_r: { supination: -75 } };
    expect(differs(now, base, [flexion])).toBe(true);
    expect(differs(now, base, [deviation])).toBe(false);
    expect(differs(now, base, [deviation, flexion])).toBe(true);
    expect(differs(base, base, [flexion, deviation, twist])).toBe(false);
  });

  it("takes a rotation neither pose names as zero", () => {
    expect(differs({}, base, [twist])).toBe(false);
    expect(differs({ forearm_r: { flexion: 0 } }, base, [twist])).toBe(false);
    expect(differs({ forearm_r: { flexion: 3 } }, base, [twist])).toBe(true);
    expect(differs({}, base, [flexion])).toBe(true);
  });

  it("puts back the rotations asked for and no others", () => {
    const now = { hand_r: { flexion: 40, deviation: 20 }, forearm_r: { flexion: 90 }, thumb_01_r: { flexion: 30 } };
    const back = restore(now, base, [flexion, twist]);
    expect(back).toEqual({
      hand_r: { flexion: 12.34, deviation: 20 },
      forearm_r: { flexion: 0 },
      thumb_01_r: { flexion: 30 },
    });
    expect(differs(back, base, [flexion, twist])).toBe(false);
    expect(now.hand_r.flexion).toBe(40); // the pose given stays as it was
  });

  it("puts back a rotation of a joint the pose does not name yet", () => {
    expect(restore({}, base, [{ joint: "radius_r", dof: "supination" }])).toEqual({ radius_r: { supination: -75 } });
  });
});

// The built model's metadata (run the pipeline first); these tests skip without it.
const path = new URL("../../../unreleased/dist/human-muscle-rig.json", import.meta.url);
const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

describe.skipIf(!meta)("the shoulder's `horizontal` slider", () => {
  if (!meta) return;
  const rig = new Rig(meta);
  const arm = (side: string) => rig.index.get(`upper_arm_${side}`)!;
  const forearmDirection = (side: string, angles: Record<string, Record<string, number>>) => {
    const p = rig.world(rig.solve(angles)).position;
    return p[rig.index.get(`forearm_${side}`)!].clone().sub(p[arm(side)]).normalize();
  };

  it("is in the shoulder box of both sides, bounded by the limits of the metadata", () => {
    for (const side of ["r", "l"]) {
      const box = handles(rig).find((h) => h.id === `shoulder_${side}`)!.box;
      expect(box.map((r) => r.dof)).toEqual(["flexion", "abduction", "horizontal", "rotation"]);
      expect(rig.limit(arm(side), "horizontal")).toEqual([-45, 90]);
    }
  });

  it("keeps its value when the slider sets it, and swings the arm with the other three unchanged", () => {
    for (const side of ["r", "l"]) {
      const joint = `upper_arm_${side}`;
      const start = { [joint]: { flexion: 10, abduction: 80, rotation: 20 } };
      const level = forearmDirection(side, start);
      // what `Viewer.setAngle` does: copy the angles and set one value; nothing reads them back
      const next = copyAngles(start);
      next[joint].horizontal = -40;
      expect(next[joint]).toEqual({ flexion: 10, abduction: 80, rotation: 20, horizontal: -40 });
      expect(differs(next, start, [{ joint, dof: "horizontal" }])).toBe(true);
      const swung = forearmDirection(side, next);
      expect(swung.angleTo(level)).toBeGreaterThan(0.3);
      expect(swung.z).toBeLessThan(level.z - 0.2); // behind the body, on both sides
    }
  });

  it("stays put while a handle that moves the arm is dragged", () => {
    const handle = handles(rig).find((h) => h.id === "wrist_r")!;
    const angles = { upper_arm_r: { abduction: 80, horizontal: -30 } };
    const point = handlePoint(rig, rig.world(rig.solve(angles)), handle);
    const next = drag(rig, angles, [0, 0, 0], handle, point.add(new THREE.Vector3(0, 0.1, 0.05)));
    expect(next.upper_arm_r.abduction).not.toBe(80); // the drag did move the arm
    expect(next.upper_arm_r.horizontal).toBe(-30);
  });
});

describe.skipIf(!meta)("the shin's `rotation` slider", () => {
  if (!meta) return;
  const rig = new Rig(meta);

  it("is in the knee box of both sides, bounded by the limits of the metadata", () => {
    for (const side of ["r", "l"]) {
      const knee = handles(rig).find((h) => h.id === `knee_${side}`)!;
      expect(knee.box.map((r) => `${r.joint}.${r.dof}`)).toEqual([`shin_${side}.flexion`, `shin_${side}.rotation`]);
      expect(rig.limit(rig.index.get(`shin_${side}`)!, "rotation")).toEqual([-30, 40]);
    }
  });

  it("is turned by no drag: knee, ankle and toes keep the shin's rotation as it was", () => {
    const starts: Angles[] = [{}, { thigh_r: { flexion: 100 }, shin_r: { flexion: 110, rotation: -20 } }];
    for (const id of ["knee_r", "ankle_r", "toes_r"]) {
      const handle = handles(rig).find((h) => h.id === id)!;
      expect(handle.drag.some((d) => d.joint === "shin_r" && d.dof === "rotation")).toBe(false);
      for (const start of starts) {
        const point = handlePoint(rig, rig.world(rig.solve(start)), handle);
        const next = drag(rig, start, [0, 0, 0], handle, point.add(new THREE.Vector3(0.08, 0.1, 0.05)));
        expect(next.shin_r?.rotation ?? 0, id).toBe(start.shin_r?.rotation ?? 0);
      }
    }
  });
});

describe.skipIf(!meta)("the grip slider", () => {
  if (!meta) return;
  const rig = new Rig(meta);

  it("closes every finger joint of the hand, the thumb's last one too", () => {
    for (const side of ["r", "l"]) {
      const { grip } = handles(rig).find((h) => h.id === `wrist_${side}`)!;
      expect(grip).toHaveLength(15); // four fingers of three joints, the thumb of three
      expect(grip).toContain(`thumb_03_${side}`);
      const fist = setGrip(rig, {}, grip, 1);
      for (const joint of grip) expect(fist[joint].flexion).toBe(rig.limit(rig.index.get(joint)!, "flexion")[1]);
      expect(gripOf(rig, fist, grip)).toBeCloseTo(1);
    }
  });
});

describe.skipIf(!meta?.jointRules)("a drag within what a body can take", () => {
  if (!meta?.jointRules) return;
  const rig = new Rig(meta);
  const body = new Together(rig, meta);
  const handle = (id: string) => handles(rig).find((h) => h.id === id)!;
  const at = (angles: Angles, id: string) => handlePoint(rig, rig.world(rig.solve(angles)), handle(id));
  /** The poses of a drag of a handle along points, each step from the pose before, as the pointer moves it. */
  const dragged = (start: Angles, id: string, points: THREE.Vector3[]) => {
    const poses = [start];
    for (const point of points) {
      poses.push(drag(rig, poses.at(-1)!, [0, 0, 0], handle(id), point, 16, undefined, { body, start }));
    }
    return poses;
  };
  const line = (from: THREE.Vector3, to: THREE.Vector3, steps: number) =>
    Array.from({ length: steps }, (_, i) => from.clone().lerp(to, (i + 1) / steps));

  it("slides a hand along the body that is drawn through it", () => {
    const start = { upper_arm_r: { flexion: 35, abduction: 10, rotation: -30 }, forearm_r: { flexion: 80 } };
    const [front, belly, hip] = [
      new THREE.Vector3(-0.1, 1.2, 0.41),
      new THREE.Vector3(-0.1, 1.2, 0.12), // 9 cm behind the front of the body
      new THREE.Vector3(-0.1, 0.98, 0.12),
    ];
    const points = [...line(front, belly, 8), ...line(belly, hip, 8)];
    const free = points.map((p) => drag(rig, start, [0, 0, 0], handle("wrist_r"), p));
    expect(free.some((a) => body.outside(a).some((b) => b.rule === "contact"))).toBe(true); // it goes in without limits
    const poses = dragged(start, "wrist_r", points);
    for (const pose of poses) expect(body.outside(pose)).toEqual([]);
    expect(at(poses[8], "wrist_r").y).toBeGreaterThan(1.15); // it stops on the chest
    expect(at(poses.at(-1)!, "wrist_r").distanceTo(hip)).toBeLessThan(0.06); // and goes on down along the body
  });

  it("turns an arm out as it is raised to the side, and back as it comes down", () => {
    const start = { upper_arm_r: { abduction: 20 } };
    const shoulder = rig.joints[rig.index.get("upper_arm_r")!].position;
    const length = at({}, "elbow_r").distanceTo(shoulder);
    const side = (degrees: number) => {
      const a = THREE.MathUtils.degToRad(degrees); // from hanging, over the side
      return new THREE.Vector3(-Math.sin(a), -Math.cos(a), 0).multiplyScalar(length).add(shoulder);
    };
    const up = Array.from({ length: 14 }, (_, i) => side(35 + 10 * i));
    const poses = dragged(start, "elbow_r", [...up, ...up.slice(0, -1).reverse()]);
    for (const pose of poses) expect(body.outside(pose)).toEqual([]);
    expect(poses[14].upper_arm_r.abduction).toBeGreaterThan(135); // past where a straight turn lets it
    expect(poses[14].upper_arm_r.rotation).toBeGreaterThan(10);
    expect(poses.at(-1)!.upper_arm_r.rotation).toBeCloseTo(0, 6);
  });

  it("brings a pose that lies outside back, never farther out", () => {
    const start = { thigh_r: { flexion: -45 } }; // a hip alone goes back 30
    const by = (angles: Angles) => Math.max(0, ...body.outside(angles).map((b) => b.by));
    const knee = at(start, "knee_r");
    const farther = dragged(start, "knee_r", [knee.clone().add(new THREE.Vector3(0, 0.1, -0.1))]).at(-1)!;
    expect(by(farther)).toBeLessThanOrEqual(by(start) + 1e-6);
    const nearer = dragged(start, "knee_r", line(knee, at({ thigh_r: { flexion: 10 } }, "knee_r"), 4)).at(-1)!;
    expect(body.outside(nearer)).toEqual([]);
  });
});
