import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { type HeldClip, clipFrames } from "./clipframes";
import { type Anchor, type Held, type Holds, toTarget } from "./holds";
import type { Hold, Vec3 } from "./meta";

const KEYS = [0, 0.35, 0.75];
const FRAMES = 23;
const frames = Array.from({ length: FRAMES }, () => [new THREE.Quaternion()]);
const level = (y: number): Hold => ({ sole: { kind: "plane", prop: "step", point: [0, y, 0], normal: [0, 1, 0] } });
const clip = (given: Partial<HeldClip>): HeldClip => ({
  ...{ rotations: frames, lift: frames.map(() => 0), holds: [], keys: KEYS },
  ...given,
});

function standing(): Holds {
  const sole = { name: "sole" } as Anchor;
  const still = (root: Vec3) => ({ turn: new THREE.Quaternion(), root });
  return {
    rig: { world: () => ({}) },
    limbs: { heldBy: () => new Set(), legs: () => [] },
    targets: (hold: Hold) =>
      Object.values(hold).map((target) => {
        const { point, normal } = target as Extract<typeof target, { kind: "plane" }>;
        return { anchor: sole, target: toTarget("plane", new THREE.Vector3(...point), new THREE.Vector3(...normal)) };
      }),
    placement: (_: unknown, held: Held[]) => still([0, held[0]?.target.point.y ?? 0, 0]),
    plumbed: () => ({ angle: 0, placed: still([0, 0, 0]) }),
  } as unknown as Holds;
}

describe("the frames of a clip whose keys lie half way between two of them", () => {
  it("are all there where gravity places the keys", () => {
    const plumb = KEYS.map((time) => ({ time, plumb: true }));
    expect([...clipFrames(standing(), clip({ plumb }))]).toHaveLength(FRAMES);
  });

  it("take a new hold at the even one, as the pipeline does, also at the last key", () => {
    const holds = KEYS.map((time, k) => ({ time, hold: level(k / 10) }));
    const heights = [...clipFrames(standing(), clip({ holds }))].map(({ root }) => root[1]);
    expect(heights).toHaveLength(FRAMES);
    expect([9, 10, 21, 22].map((f) => heights[f])).toEqual([0, 0.1, 0.1, 0.2]);
  });

  it("go on to the end where one key lets go of everything and the next lands on the same frame", () => {
    const holds = [
      { time: 0, hold: level(0) },
      { time: 0.34, hold: {} },
      { time: 0.35, hold: level(0.1) },
    ];
    const heights = [...clipFrames(standing(), clip({ holds }))].map(({ root }) => root[1]);
    expect(heights).toHaveLength(FRAMES);
    expect([9, 10, 22].map((f) => heights[f])).toEqual([0, 0.1, 0.1]);
  });
});
