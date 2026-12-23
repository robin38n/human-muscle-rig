import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Meta, Vec3 } from "./meta";
import {
  AXES,
  type Place,
  aimFor,
  apart,
  bodyFrame,
  fromPlace,
  moveAxis,
  moveBack,
  placeOf,
  placeRange,
  reach,
  toPlace,
} from "./position";
import { type Angles, Rig, fromRotations } from "./rig";
import { type Handle, handles } from "./solver";

const turn = (x: number, y: number, z: number, degrees: number) =>
  new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(x, y, z), THREE.MathUtils.degToRad(degrees));
const xyz = (v: THREE.Vector3) => v.toArray().map((n) => Math.round(n * 1e6) / 1e6 || 0);
const near = (place: Place, expected: Place, digits = 6) =>
  AXES.forEach((axis) => expect(place[axis], axis).toBeCloseTo(expected[axis], digits));

describe("bodyFrame", () => {
  const pelvis = new THREE.Vector3(0.3, 0.9, -0.2);

  it("counts to the figure's left and front from the floor below the pelvis", () => {
    const frame = bodyFrame(pelvis, new THREE.Quaternion());
    expect(xyz(frame.origin)).toEqual([0.3, 0, -0.2]);
    expect(xyz(frame.side)).toEqual([1, 0, 0]);
    expect(xyz(frame.front)).toEqual([0, 0, 1]);
  });

  it("turns with the figure", () => {
    const frame = bodyFrame(pelvis, turn(0, 1, 0, 90));
    expect(xyz(frame.side)).toEqual([0, 0, -1]);
    expect(xyz(frame.front)).toEqual([1, 0, 0]);
  });

  it("stays on the floor for a figure that leans or lies", () => {
    for (const rotation of [turn(1, 0, 0, 30), turn(1, 0, 0, -90), turn(1, 0, 0, 90)]) {
      const frame = bodyFrame(pelvis, rotation);
      expect(xyz(frame.side)).toEqual([1, 0, 0]);
      expect(xyz(frame.front)).toEqual([0, 0, 1]);
    }
  });

  it("keeps left and front the figure's own when it stands on its hands", () => {
    const frame = bodyFrame(pelvis, turn(0, 0, 1, 180));
    expect(xyz(frame.side)).toEqual([-1, 0, 0]);
    expect(xyz(frame.front)).toEqual([0, 0, 1]);
  });

  it("follows the front when the figure lies on one side", () => {
    const frame = bodyFrame(pelvis, turn(0, 0, 1, -90));
    expect(xyz(frame.front)).toEqual([0, 0, 1]);
    expect(xyz(frame.side)).toEqual([1, 0, 0]);
  });

  it("turns a point into a place and back", () => {
    for (const rotation of [new THREE.Quaternion(), turn(0, 1, 0, 40), turn(0, 0, 1, 180), turn(1, 2, 3, 70)]) {
      const frame = bodyFrame(pelvis, rotation);
      const point = new THREE.Vector3(-0.4, 1.3, 0.25);
      expect(toPlace(frame, point).height).toBe(1.3);
      expect(fromPlace(frame, toPlace(frame, point)).distanceTo(point)).toBeLessThan(1e-12);
    }
  });
});

describe("aimFor", () => {
  const hip = { height: 0.9, side: 0.1, front: 0 };
  const thigh = { pivot: 0, radius: 0.4, inner: 0.4 }; // one bone: the knee stays on a sphere
  const leg = { pivot: 0, radius: 0.8, inner: 0 };
  const hanging = { height: 0.5, side: 0.1, front: 0 };
  const far = (place: Place) => Math.hypot(...AXES.map((axis) => place[axis] - hip[axis]));

  it("swings a hanging bone forward when it is raised", () => {
    const aim = aimFor(hip, thigh, hanging, "height", 0.7);
    near(aim, { height: 0.7, side: 0.1, front: Math.sqrt(0.4 ** 2 - 0.2 ** 2) });
    expect(far(aim)).toBeCloseTo(0.4, 9);
  });

  it("keeps a bone on the side of the pivot it is clearly on", () => {
    const behind = { height: 0.6, side: 0.1, front: -Math.sqrt(0.4 ** 2 - 0.3 ** 2) };
    expect(aimFor(hip, thigh, behind, "height", 0.7).front).toBeCloseTo(-Math.sqrt(0.4 ** 2 - 0.2 ** 2), 9);
    const raised = { height: 1.2, side: 0.1, front: Math.sqrt(0.4 ** 2 - 0.3 ** 2) };
    expect(aimFor(hip, thigh, raised, "front", 0.1).height).toBeCloseTo(0.9 + Math.sqrt(0.4 ** 2 - 0.1 ** 2), 9);
  });

  it("lets a bone rise when it goes sideways or forward", () => {
    near(aimFor(hip, thigh, hanging, "side", 0.3), { height: 0.9 - Math.sqrt(0.12), side: 0.3, front: 0 });
    near(aimFor(hip, thigh, hanging, "front", -0.2), { height: 0.9 - Math.sqrt(0.12), side: 0.1, front: -0.2 });
  });

  it("stops at the end of the reach", () => {
    near(aimFor(hip, thigh, hanging, "height", 2), { height: 1.3, side: 0.1, front: 0 });
    near(aimFor(hip, leg, { height: 0.5, side: 0.4, front: 0.3 }, "side", -3), { height: 0.9, side: -0.7, front: 0 });
  });

  it("leaves the other two axes of a longer chain alone while they are within reach", () => {
    const from = { height: 0.5, side: 0.4, front: 0.3 };
    expect(aimFor(hip, leg, from, "height", 1.5)).toEqual({ height: 1.5, side: 0.4, front: 0.3 });
    expect(aimFor(hip, leg, from, "front", -0.2)).toEqual({ height: 0.5, side: 0.4, front: -0.2 });
  });

  it("gives way forward first and sideways last near the end of the reach", () => {
    const from = { height: 0.5, side: 0.4, front: 0.3 };
    const high = aimFor(hip, leg, from, "height", 1.6);
    near(high, { height: 1.6, side: 0.4, front: Math.sqrt(0.8 ** 2 - 0.7 ** 2 - 0.3 ** 2) });
    const higher = aimFor(hip, leg, from, "height", 1.69);
    near(higher, { height: 1.69, side: 0.1 + Math.sqrt(0.8 ** 2 - 0.79 ** 2), front: 0 });
    for (const aim of [high, higher]) expect(far(aim)).toBeCloseTo(0.8, 9);
  });

  it("keeps a chain that cannot fold up away from its pivot", () => {
    const aim = aimFor(
      hip,
      { pivot: 0, radius: 0.8, inner: 0.2 },
      { height: 0.9, side: 0.1, front: 0.5 },
      "front",
      0.05,
    );
    near(aim, { height: 0.9 - Math.sqrt(0.2 ** 2 - 0.05 ** 2), side: 0.1, front: 0.05 });
  });
});

// A leg on a pelvis: +x is the figure's left, +y up, +z its front.
const leg = {
  joints: [
    { name: "root", parent: null, position: [0, 0, 0], dof: { rotation: [0, 1, 0] } },
    { name: "pelvis", parent: "root", position: [0, 1, 0], dof: { rotation: [0, 1, 0] } },
    {
      name: "thigh_l",
      parent: "pelvis",
      position: [0.1, 0.9, 0],
      dof: { flexion: [-1, 0, 0], abduction: [0, 0, 1] },
      limits: { flexion: { limit: [-30, 120], easy: [-20, 90] }, abduction: { limit: [-20, 60], easy: [-10, 40] } },
    },
    {
      name: "shin_l",
      parent: "thigh_l",
      position: [0.1, 0.5, 0],
      dof: { flexion: [1, 0, 0] },
      limits: { flexion: { limit: [0, 150], easy: [0, 130] } },
    },
    { name: "foot_l", parent: "shin_l", position: [0.1, 0.1, 0], dof: { dorsiflexion: [-1, 0, 0] } },
  ],
} as unknown as Meta;

describe("the place of a handle", () => {
  const rig = new Rig(leg);
  const byId = Object.fromEntries(handles(rig).map((h) => [h.id, h]));
  const { pelvis, hip_l: hip, knee_l: knee, ankle_l: ankle } = byId;
  const here: Vec3 = [0, 0, 0];
  const at = (handle: Handle, angles: Angles, root = here) => placeOf(rig, rig.world(rig.solve(angles), root), handle);

  it("is its height above the floor and its distance from the pelvis along the floor", () => {
    near(at(knee, {}), { height: 0.5, side: 0.1, front: 0 });
    near(at(knee, {}, [0.4, 0.2, -1]), { height: 0.7, side: 0.1, front: 0 });
    near(at(knee, { thigh_l: { flexion: 90 } }), { height: 0.9, side: 0.1, front: 0.4 });
    near(at(pelvis, {}), { height: 1, side: 0, front: 0 });
  });

  it("is the same wherever the figure looks", () => {
    const bent = { thigh_l: { flexion: 40, abduction: 15 }, shin_l: { flexion: 30 } };
    const turns: Angles[] = [{ root: { rotation: 135 } }, { pelvis: { rotation: -60 } }];
    for (const turned of turns) near(at(ankle, { ...bent, ...turned }), at(ankle, bent));
  });

  it("reaches as far as the bones between the joints a drag turns", () => {
    const thigh = rig.index.get("thigh_l")!;
    expect(reach(rig, knee)).toEqual({ pivot: thigh, radius: expect.closeTo(0.4, 9), inner: expect.closeTo(0.4, 9) });
    // the knee bends by 150°: the ankle comes no nearer to the hip than that leaves
    const folded = 0.8 * Math.sin(Math.PI / 12);
    expect(reach(rig, ankle)).toEqual({
      pivot: thigh,
      radius: expect.closeTo(0.8, 9),
      inner: expect.closeTo(folded, 9),
    });
    expect(reach(rig, pelvis)).toBeNull();
    expect(reach(rig, hip)).toBeNull();
    expect(reach(rig, { ...knee, offset: [0, 0.03, 0.04] })?.radius).toBeCloseTo(Math.hypot(0.37, 0.04), 9);
  });

  it("ranges over that reach around the hip, and not below the floor", () => {
    const range = (handle: Handle, root = here) => placeRange(rig, rig.world(rig.solve({}), root), handle);
    const ends = (r: [number, number]) => r.map((v) => Math.round(v * 1e6) / 1e6);
    expect(ends(range(knee)!.height)).toEqual([0.5, 1.3]);
    expect(ends(range(knee)!.side)).toEqual([-0.3, 0.5]);
    expect(ends(range(knee)!.front)).toEqual([-0.4, 0.4]);
    expect(ends(range(ankle)!.height)).toEqual([0.1, 1.7]);
    expect(ends(range(ankle, [0, -0.5, 0])!.height)).toEqual([0, 1.2]);
    expect(range(pelvis)).toBeNull();
    expect(range(hip)).toBeNull();
  });

  it("holds every place the chain can take", () => {
    for (const flexion of [-30, 0, 45, 120]) {
      for (const abduction of [-20, 20, 60]) {
        const angles = { thigh_l: { flexion, abduction }, shin_l: { flexion: flexion + 30 }, root: { rotation: 50 } };
        const world = rig.world(rig.solve(angles));
        const place = placeOf(rig, world, ankle);
        const range = placeRange(rig, world, ankle)!;
        for (const axis of AXES) {
          expect(place[axis]).toBeGreaterThanOrEqual(range[axis][0] - 1e-9);
          expect(place[axis]).toBeLessThanOrEqual(range[axis][1] + 1e-9);
        }
      }
    }
  });

  it("raises a knee by swinging it forward", () => {
    const angles = moveAxis(rig, {}, here, knee, at(knee, {}), "height", 0.7);
    near(at(knee, angles), { height: 0.7, side: 0.1, front: Math.sqrt(0.12) }, 3);
    expect(angles.thigh_l.flexion).toBeCloseTo(60, 0);
  });

  it("sets one axis of a leg and leaves the other two", () => {
    const bent = { thigh_l: { flexion: 40, abduction: 15 }, shin_l: { flexion: 60 } };
    const from = at(ankle, bent);
    for (const axis of AXES) {
      const got = at(ankle, moveAxis(rig, bent, here, ankle, from, axis, from[axis] + 0.1));
      near(got, { ...from, [axis]: from[axis] + 0.1 }, 3);
    }
  });

  it("moves along the figure's own front when it is turned", () => {
    const turned = { root: { rotation: 90 } };
    const angles = moveAxis(rig, turned, here, ankle, at(ankle, turned), "front", 0.25);
    near(at(ankle, angles), { height: 0.9 - Math.sqrt(0.8 ** 2 - 0.25 ** 2), side: 0.1, front: 0.25 }, 3);
    expect(angles.root).toEqual({ rotation: 90 });
  });

  it("stops short of a place beyond the limits and stays inside them", () => {
    const angles = moveAxis(rig, {}, here, knee, at(knee, {}), "front", -0.4); // straight back
    expect(angles.thigh_l.flexion).toBeGreaterThanOrEqual(-30);
    const got = at(knee, angles);
    expect(got.front).toBeGreaterThan(-0.4 * Math.sin(Math.PI / 6) - 1e-3);
    expect(apart(got.front, -0.4)).toBe(true);
  });

  it("leaves a handle that only turns where it is", () => {
    const before = { thigh_l: { flexion: 20 } };
    expect(moveAxis(rig, before, here, hip, at(hip, before), "height", 2)).toBe(before);
  });

  it("puts one axis back and leaves the other two where they are", () => {
    const start = { angles: { thigh_l: { flexion: 20 }, shin_l: { flexion: 40 } }, rootTranslation: here };
    const moved = { thigh_l: { flexion: 50, abduction: 20 }, shin_l: { flexion: 60 } };
    const got = at(ankle, moveBack(rig, moved, here, ankle, "side", start));
    near(got, { ...at(ankle, moved), side: at(ankle, start.angles).side }, 3);
  });

  it("measures the way back from the floor the figure stood on then", () => {
    const start = {
      angles: { thigh_l: { flexion: 20 }, shin_l: { flexion: 40 } },
      rootTranslation: [0, 0.2, 0] as Vec3,
    };
    const moved = { thigh_l: { flexion: 60 }, shin_l: { flexion: 40 } };
    const got = at(ankle, moveBack(rig, moved, here, ankle, "height", start));
    expect(got.height).toBeCloseTo(at(ankle, start.angles, start.rootTranslation).height, 3);
  });

  it("comes back to a stretched leg exactly once each axis is put back", () => {
    const start = { angles: { thigh_l: { abduction: 5 } }, rootTranslation: here };
    const was = at(ankle, start.angles);
    let angles: Angles = { thigh_l: { flexion: 50, abduction: 25 }, shin_l: { flexion: 70 } };
    expect(AXES.every((axis) => apart(at(ankle, angles)[axis], was[axis]))).toBe(true);
    for (const axis of AXES) angles = moveBack(rig, angles, here, ankle, axis, start);
    expect(at(ankle, angles)).toEqual(was);
    expect(angles.thigh_l).toEqual({ flexion: 0, abduction: 5 });
    expect(angles.shin_l).toEqual({ flexion: 0 });
  });

  it("tells lengths apart beyond what the solver leaves", () => {
    expect(apart(0.5, 0.5004)).toBe(false);
    expect(apart(0.5, 0.502)).toBe(true);
  });
});

// The built model's metadata (run the pipeline first); the tests skip without it.
const path = new URL("../../../unreleased/dist/human-muscle-rig.json", import.meta.url);
const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;

describe.skipIf(!meta)("places on the built model", () => {
  if (!meta) return;
  const rig = new Rig(meta);
  const all = handles(rig);
  const byId = Object.fromEntries(all.map((h) => [h.id, h]));
  const at = (id: string, angles: Angles) => placeOf(rig, rig.world(rig.solve(angles)), byId[id]);

  it("measures a limb's reach from the joint a drag turns first", () => {
    const chain = (id: string) => reach(rig, byId[id])!;
    const pivot = (id: string) => rig.joints[chain(id).pivot].name;
    expect(pivot("wrist_r")).toBe("upper_arm_r");
    expect(pivot("ankle_l")).toBe("thigh_l");
    expect(pivot("head")).toBe("neck_01");
    expect(pivot("chest")).toBe("spine_01");
    expect(chain("wrist_r").radius).toBeGreaterThan(0.45);
    expect(chain("wrist_r").radius).toBeLessThan(0.6);
    expect(chain("ankle_l").radius).toBeGreaterThan(0.7);
    expect(chain("ankle_l").radius).toBeLessThan(0.95);
    expect(chain("wrist_r").inner).toBeGreaterThan(0.05); // an elbow does not fold flat
    expect(chain("wrist_r").inner).toBeLessThan(0.2);
    expect(chain("head").inner).toBeGreaterThan(0.9 * chain("head").radius); // a neck hardly shortens
    for (const id of ["elbow_r", "knee_l", "toes_r"]) expect(chain(id).inner, id).toBe(chain(id).radius);
    expect(pivot("shoulder_l")).toBe("shoulder_l"); // drawn up at the breastbone, forward with the blade beside it
    expect(chain("shoulder_l").inner).toBeGreaterThan(0.9 * chain("shoulder_l").radius);
    for (const id of ["pelvis", "hip_r", "hip_l"]) expect(reach(rig, byId[id]), id).toBeNull();
  });

  it("finds every handle inside its range in every pose, at or above the floor", () => {
    for (const [name, pose] of Object.entries(meta!.poses)) {
      const world = rig.world(fromRotations(rig, pose.rotations), pose.rootTranslation);
      for (const handle of all) {
        const place = placeOf(rig, world, handle);
        expect(place.height, `${name} ${handle.id}`).toBeGreaterThan(-0.02);
        const range = placeRange(rig, world, handle);
        if (!range) continue;
        for (const axis of AXES) {
          expect(place[axis], `${name} ${handle.id} ${axis}`).toBeGreaterThanOrEqual(range[axis][0] - 1e-6);
          expect(place[axis], `${name} ${handle.id} ${axis}`).toBeLessThanOrEqual(range[axis][1] + 1e-6);
        }
      }
    }
  });

  it("puts the right hand to the right and the left hand to the left of a standing figure", () => {
    const pose = meta!.poses.stand ?? meta!.poses.rest;
    const world = rig.world(fromRotations(rig, pose.rotations), pose.rootTranslation);
    expect(placeOf(rig, world, byId.wrist_r).side).toBeLessThan(-0.1);
    expect(placeOf(rig, world, byId.wrist_l).side).toBeGreaterThan(0.1);
    expect(placeOf(rig, world, byId.toes_l).front).toBeGreaterThan(0.05);
    expect(placeOf(rig, world, byId.head).height).toBeGreaterThan(1.4);
  });

  it("raises a hand to a height asked for and keeps the other two axes", () => {
    const start = at("wrist_l", {});
    const angles = moveAxis(rig, {}, [0, 0, 0], byId.wrist_l, start, "height", start.height + 0.3);
    const got = at("wrist_l", angles);
    const target = { ...start, height: start.height + 0.3 };
    for (const axis of AXES) expect(apart(got[axis], target[axis]), axis).toBe(false);
  });

  it("lifts a knee and an elbow of the standing figure forward", () => {
    for (const id of ["knee_r", "elbow_l"]) {
      const start = at(id, {});
      const got = at(id, moveAxis(rig, {}, [0, 0, 0], byId[id], start, "height", start.height + 0.1));
      expect(apart(got.height, start.height + 0.1), id).toBe(false);
      expect(got.front, id).toBeGreaterThan(start.front + 0.1);
      expect(apart(got.side, start.side), id).toBe(false);
    }
  });

  it("stretches an arm upwards at the top of its range", () => {
    const start = at("wrist_r", {});
    const top = placeRange(rig, rig.world(rig.solve({})), byId.wrist_r)!.height[1];
    let angles: Angles = {};
    for (let step = 1; step <= 10; step++) {
      const value = start.height + ((top - start.height) * step) / 10;
      angles = moveAxis(rig, angles, [0, 0, 0], byId.wrist_r, start, "height", value);
    }
    expect(at("wrist_r", angles).height).toBeGreaterThan(top - 0.05);
  });
});
