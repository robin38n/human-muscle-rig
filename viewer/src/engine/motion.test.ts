import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { type Skin, Holds, turned } from "./holds";
import type { Hold, HoldSpec, HoldTarget, Meta, MotionFile, PoseSpec, PropSpec, Quat, TargetSpec, Vec3 } from "./meta";
import { type Angles, Rig, fromRotations } from "./rig";

// The examples as motion data (dist/human-muscle-rig.motion.json) give the metadata's poses and the clips' keys through Rig.solve and
// Holds, as the pipeline solves them (build/verify/motion.json). The tests skip without the built files.
const read = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
const meta: Meta | null = read("../../../unreleased/dist/human-muscle-rig.json");
const examples: MotionFile | null = meta?.files.motion ? read(`../../../unreleased/dist/${meta.files.motion}`) : null;
const reference: {
  jointNames: string[];
  solved: Record<string, Quat[]>;
  frames: Record<
    string,
    { held: boolean; keys: { time: number; pose: string; rotations: Quat[]; rootTranslation: Vec3 }[] }
  >;
  surfaces: Record<string, Skin>;
} | null = read("../../../build/verify/motion.json");

const METRES = 1e-4; // as holds.test.ts
const DEGREES = 0.01;
const FACES: Record<string, [number, number]> = {
  top: [1, 1],
  bottom: [1, -1],
  left: [0, 1],
  right: [0, -1],
  front: [2, 1],
  back: [2, -1],
}; // a face of a box: the axis it looks along and the sign
const quats = (rotations: Quat[]) => rotations.map((q) => new THREE.Quaternion(...q).normalize());
const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));
const metres = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** The angles of a pose of a motion file that needs nothing else: every joint by its own name. */
const anglesOf = (spec: PoseSpec): Angles => spec.angles ?? {};

/** The legs a pose or key bends to its held feet, by thigh joint: a twin stands for both. */
const reachOf = (written: string[] | undefined, rig: Rig) =>
  (written ?? []).flatMap((name) => (rig.index.has(name) ? [name] : [`${name}_r`, `${name}_l`]));

/** Where a target of a motion file holds its anchor, in the form of the metadata (docs/INTEGRATION.md). */
function targetOf(written: TargetSpec, props: PropSpec[]): HoldTarget {
  if (written.pin) return { kind: "pin" };
  const { at, face } = written;
  const prop = written.prop!;
  if (prop === "floor") return { kind: "plane", prop, point: [0, 0, 0], normal: [0, 1, 0] };
  const p = props.find((candidate) => candidate.id === prop)!;
  const unit = (i: number, sign = 1) => [0, 1, 2].map((k) => (k === i ? sign : 0)) as Vec3;
  const along = (d: Vec3, s: number) => p.at.map((v, k) => v + s * d[k]) as Vec3;
  if (p.kind === "ring") {
    // as docs/INTEGRATION.md "Equipment": as far below `at` as the taut strap and the leaning ring reach
    const [x, z] = written.swing ?? [0, 0];
    const phi = ((written.tilt ?? 0) * Math.PI) / 180;
    const reach = 2 * p.radius! * Math.cos(phi) + Math.sqrt(p.strap! ** 2 - (2 * p.radius! * Math.sin(phi)) ** 2);
    const point: Vec3 = [p.at[0] + x, p.at[1] - Math.sqrt(reach ** 2 - x * x - z * z), p.at[2] + z];
    return { kind: "point", prop, point, tilt: written.tilt ?? 0 };
  }
  if (p.kind === "cylinder") {
    const axis = unit("xyz".indexOf(p.axis!));
    return at === undefined
      ? { kind: "line", prop, point: p.at, axis }
      : { kind: "point", prop, point: along(axis, at) };
  }
  const [i, sign] = FACES[face ?? "top"];
  const normal = unit(i, sign);
  return { kind: "plane", prop, point: along(normal, p.size![i] / 2), normal };
}

/** A hold of a motion file in the form of the metadata: an anchor named without its side stands for both twins. */
function holdOf(spec: HoldSpec, props: PropSpec[], anchors: Meta["anchors"]): Hold {
  const out: Hold = {};
  for (const [name, written] of Object.entries(spec)) {
    for (const anchor of name in anchors ? [name] : [`${name}_r`, `${name}_l`]) out[anchor] = targetOf(written, props);
  }
  return out;
}

describe.skipIf(!meta || !examples || !reference)("the examples as motion data", () => {
  if (!meta || !examples || !reference) return;
  const rig = new Rig(meta);
  const holds = new Holds(meta!, rig, (name) => reference!.surfaces[name]);
  const poses = examples!.poses!;
  const props = (setup?: string) => (setup ? examples!.setups![setup].props : []);

  it("lists the joints in the same order", () => {
    expect(rig.joints.map((j) => j.name)).toEqual(reference!.jointNames);
  });

  it("holds every pose of the metadata and every key's pose, each needing nothing else", () => {
    const keyed = Object.values(examples!.clips!).flatMap((clip) => clip.keys.map((key) => key.pose));
    for (const name of [...Object.keys(meta!.poses), ...keyed]) expect(poses[name], name).toBeDefined();
    for (const [name, spec] of Object.entries(poses)) {
      expect(spec.base, name).toBeUndefined();
      expect(spec.hang, name).toBeUndefined();
      expect(spec.chains, name).toBeUndefined();
      if (spec.setup) expect(examples!.setups![spec.setup], name).toBeDefined();
      for (const [joint, angles] of Object.entries(anglesOf(spec))) {
        const j = rig.index.get(joint);
        expect(j, `${name}: ${joint}`).toBeDefined();
        const dof = rig.joints[j!].dof.map(([dofName]) => dofName);
        for (const [rotation, angle] of Object.entries(angles)) {
          expect(dof, `${name}: ${joint}.${rotation}`).toContain(rotation);
          expect(typeof angle, `${name}: ${joint}.${rotation}`).toBe("number");
        }
      }
    }
  });

  it("gives the pipeline's rotations of every pose from its angles", () => {
    for (const [name, spec] of Object.entries(poses)) {
      const q = rig.solve(anglesOf(spec));
      const solved = quats(reference!.solved[name]);
      const worst = Math.max(...rig.joints.map((j) => degrees(q[j.index], solved[j.index])));
      expect(worst, name).toBeLessThan(DEGREES);
    }
  });

  it("gives every pose of the metadata: its rotations, hold and root translation", () => {
    for (const [name, baked] of Object.entries(meta!.poses)) {
      const spec = poses[name];
      const hold = spec.hold ? holdOf(spec.hold, props(spec.setup), meta!.anchors) : {};
      expect(Object.keys(hold).sort(), name).toEqual(Object.keys(baked.hold ?? {}).sort());
      for (const [anchor, target] of Object.entries(hold)) {
        const shipped = baked.hold![anchor];
        expect(target.kind, `${name}: ${anchor}`).toBe(shipped.kind);
        if (target.kind === "pin" || shipped.kind === "pin") continue;
        if (target.kind === "body" || shipped.kind === "body") continue; // the examples hold no place on the body
        expect(target.prop).toBe(shipped.prop);
        const vectors = (t: Exclude<HoldTarget, { kind: "pin" | "body" }>) => [
          t.point,
          ...("axis" in t ? [t.axis] : []),
          ...("normal" in t ? [t.normal] : []),
        ];
        const ours = vectors(target).flat();
        vectors(shipped)
          .flat()
          .forEach((v, k) => expect(ours[k], `${name}: ${anchor}`).toBeCloseTo(v, 6));
      }
      const q = rig.solve(anglesOf(spec));
      const reach = reachOf((spec as PoseSpec & { reach?: string[] }).reach, rig);
      const { turn, root, rotations } = holds.pose(q, hold, spec.lift ?? 0, reach);
      const placed = rotations ?? turned(q, turn);
      const expected = fromRotations(rig, baked.rotations);
      const worst = Math.max(...rig.joints.map((j) => degrees(placed[j.index], expected[j.index])));
      expect(worst, name).toBeLessThan(DEGREES);
      expect(metres(root, baked.rootTranslation), name).toBeLessThan(METRES);
    }
  });

  it("gives the baked frames of the clips at their keys that stop on a frame", () => {
    expect(Object.keys(reference!.frames).sort()).toEqual(Object.keys(examples!.clips!).sort());
    for (const [clip, { held, keys }] of Object.entries(reference!.frames)) {
      expect(keys.length, clip).toBeGreaterThan(1);
      // legs that reach bend to the held feet frame by frame (holds.test.ts holds them to the pipeline)
      const written = examples!.clips![clip].keys.flatMap((key) => [
        ...((key as { reach?: string[] }).reach ?? []),
        ...((poses[key.pose] as { reach?: string[] }).reach ?? []),
      ]);
      const legs = reachOf(written, rig).map((thigh) => rig.index.get(thigh)!);
      const bent = (j: number): boolean => legs.includes(j) || (j > 0 && bent(rig.joints[j].parent));
      const easing = (j: number) => bent(j) || (rig.joints[j].ease !== undefined && bent(rig.joints[j].ease!.of));
      for (const key of keys) {
        const where = `${clip} at ${key.time} s`;
        const spec = poses[key.pose];
        const q = rig.solve(anglesOf(spec));
        const frame = quats(key.rotations);
        // held clips: the holds may turn the root, and place each frame after the one before (pins)
        const worst = Math.max(
          ...rig.joints
            .filter((j) => (!held || j.index) && !easing(j.index))
            .map((j) => degrees(q[j.index], frame[j.index])),
        );
        expect(worst, where).toBeLessThan(DEGREES);
        if (held) continue;
        const { root } = holds.placement(q, [], { lift: spec.lift ?? 0 });
        expect(metres(root, key.rootTranslation), where).toBeLessThan(METRES);
      }
    }
  });
});
