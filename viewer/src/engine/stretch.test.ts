import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Meta } from "./meta";
import { Rig, fromRotations } from "./rig";
import { Stretch, wrapped } from "./stretch";

// The built model and the pipeline's stretch of its poses (run the pipeline first); those tests skip without them.
const read = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? JSON.parse(readFileSync(url, "utf8")) : null;
};
const meta: Meta | null = read("../../../unreleased/dist/human-muscle-rig.json");
const reference: { threshold: number; full: number; poses: Record<string, Record<string, number>> } | null = read(
  "../../../build/verify/stretch.json",
);

describe("wrapped", () => {
  const c = new THREE.Vector3();
  const side = new THREE.Vector3(0, 0, 1);
  const p = new THREE.Vector3(0, 0.2, 0.02);
  const q = new THREE.Vector3(0, -0.2, 0.02);
  const restAngle = Math.PI - 2 * Math.atan2(0.02, 0.2);
  // the lower point turned about the hinge, and the side with it by half (positive takes the point back)
  const turned = (v: THREE.Vector3, degrees: number) =>
    v.clone().applyAxisAngle(new THREE.Vector3(1, 0, 0), THREE.MathUtils.degToRad(degrees));

  it("goes straight at rest and on the inside of a bend", () => {
    expect(wrapped(p, q, c, 0.02, side)).toBeCloseTo(0.4, 9);
    const forward = turned(q, -90);
    expect(wrapped(p, forward, c, 0.02, turned(side, -45))).toBeCloseTo(p.distanceTo(forward), 9);
  });

  it("runs round the joint on the outside of a bend", () => {
    const a = Math.hypot(0.2, 0.02);
    const expected = 2 * Math.sqrt(a * a - 0.0004) + 0.02 * (restAngle + Math.PI / 2 - 2 * Math.acos(0.02 / a));
    expect(wrapped(p, turned(q, 90), c, 0.02, turned(side, 45))).toBeCloseTo(expected, 9);
  });

  it("turns from the short way to round its side without a jump as the side turns behind", () => {
    const far = new THREE.Vector3(0, 0.2, 0);
    const other = turned(far, 100); // 100 degrees apart seen from the joint
    const middle = far.clone().add(other).normalize();
    const lengths = Array.from({ length: 721 }, (_, i) => {
      const t = THREE.MathUtils.degToRad(i / 4); // from the middle of the short way, square to it, to behind it
      const s = middle
        .clone()
        .multiplyScalar(Math.cos(t))
        .add(new THREE.Vector3(Math.sin(t), 0, 0));
      return wrapped(far, other, c, 0.02, s);
    });
    const touching = 2 * Math.acos(0.1);
    expect(lengths[0]).toBeCloseTo(far.distanceTo(other), 9);
    expect(lengths[720]).toBeCloseTo(
      2 * Math.sqrt(0.04 - 0.0004) + 0.02 * (THREE.MathUtils.degToRad(260) - touching),
      9,
    );
    expect(lengths[360]).toBeCloseTo(0.4 * Math.sin(THREE.MathUtils.degToRad(70)), 9); // square: 140 apart, straight
    const steps = lengths.slice(1).map((l, i) => l - lengths[i]);
    expect(Math.min(...steps)).toBeGreaterThan(-1e-12);
    expect(Math.max(...steps)).toBeLessThan(0.05 * (lengths[720] - lengths[0]));
  });
});

describe.skipIf(!meta || !reference)("stretch on the built model", () => {
  if (!meta || !reference) return;
  const rig = new Rig(meta);
  const stretch = new Stretch(meta!, rig);
  const ratios = (pose: string) => stretch.ratios(fromRotations(rig, meta!.poses[pose].rotations));

  // the poses of the metadata carry their rotations to 6 digits, the pipeline measured them unrounded
  it("measures every pose as the pipeline does", () => {
    expect(stretch.threshold).toBe(reference!.threshold);
    for (const [pose, expected] of Object.entries(reference!.poses)) {
      const got = ratios(pose);
      expect([...got.keys()].sort(), pose).toEqual(Object.keys(expected).sort());
      for (const [id, ratio] of Object.entries(expected)) expect(got.get(id)!, `${pose} ${id}`).toBeCloseTo(ratio, 4);
    }
  });

  it("shows the hamstrings in front and psoas and pectineus behind as stretched in the front split", () => {
    const cellOf = new Map(meta!.structures.map((s) => [s.id, s.cell]));
    const cells = stretch.stretchedCells(fromRotations(rig, meta!.poses.front_split.rotations));
    for (const id of ["semitendinosus_r", "biceps_femoris_long_r", "psoas_major_l", "pectineus_l"]) {
      expect(cells.has(cellOf.get(id)!), id).toBe(true);
    }
    expect(cells.has(cellOf.get("iliacus_r")!)).toBe(false);
    expect(stretch.stretchedCells(fromRotations(rig, meta!.poses.stand.rotations)).size).toBe(0);
  });

  it("gives each stretched structure how far beyond the threshold it is, as the pipeline's ratios say", () => {
    expect(stretch.full).toBe(reference!.full);
    const { threshold, full } = reference!;
    const cellOf = new Map(meta!.structures.map((s) => [s.id, s.cell]));
    for (const pose of ["front_split", "deep_lunge", "arms_overhead"]) {
      const cells = stretch.stretchedCells(fromRotations(rig, meta!.poses[pose].rotations));
      for (const [id, ratio] of Object.entries(reference!.poses[pose])) {
        if (ratio < threshold + 1e-4) continue; // at the threshold the rounding of the rotations decides
        const expected = Math.min((ratio - threshold) / (full - threshold), 1);
        expect(cells.get(cellOf.get(id)!)!, `${pose} ${id}`).toBeCloseTo(expected, 2);
      }
    }
    const split = stretch.stretchedCells(fromRotations(rig, meta!.poses.front_split.rotations));
    expect(split.get(cellOf.get("semitendinosus_r")!)).toBe(1); // the hamstrings of the front leg: full
  });
});
