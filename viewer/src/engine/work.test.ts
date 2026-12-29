import { describe, expect, it } from "vitest";
import { built } from "./built";
import { type Held, Holds } from "./holds";
import type { Clip, Hold, Meta, Pose, Quat, Vec3 } from "./meta";
import { Pulls } from "./pulls";
import { Rig, fromRotations } from "./rig";
import { Columns, Course, Work, shareLoad } from "./work";

describe("shareLoad", () => {
  // two muscles over one joint, the second with twice the torque, and a stop that takes 5 of it at most
  const shared = (load: number) => {
    const columns = new Columns();
    for (const [torque, cost, most] of [
      [10, 1],
      [20, 1],
      [1, 1e-4, 5],
    ]) {
      columns.put(0, torque);
      columns.end(cost, most);
    }
    return shareLoad(columns, Float64Array.of(load), Float64Array.of(1), 2);
  };

  it("meets the load, the stronger muscle working harder", () => {
    const { x, residual } = shared(17);
    expect(10 * x[0] + 20 * x[1] + x[2] + residual[0]).toBeCloseTo(17, 3);
    expect(x[2]).toBeCloseTo(5, 6);
    expect(x[1] / x[0]).toBeCloseTo(Math.SQRT2, 1); // the gain of each is its square
    expect(Math.abs(residual[0])).toBeLessThan(0.1);
  });

  it("lets nothing pull that would only add to the load", () => {
    const { x, residual } = shared(-8);
    expect([...x]).toEqual([0, 0, 0]);
    expect(residual[0]).toBeCloseTo(-8, 3);
  });
});

interface Baked {
  clips: (Clip & { frames: number; rotations: Record<string, Quat[]>; rootTranslation: Vec3[] })[];
}
interface Reference {
  poses: Record<string, { work: Record<string, number>; falls: boolean; needs: number }>;
  clips: Record<string, { time: number; work: Record<string, number>; falls: boolean; needs: number }[]>;
}

const NEAR = 0.003; // of its work a muscle may be off the pipeline's

describe.each([
  ["male", "unreleased/dist/human-muscle-rig.json", "build/verify"],
  ["female", "unreleased/dist-female/human-muscle-rig.female.json", "build/female/verify"],
])("the work on the built %s model", (_, metadata, verify) => {
  const meta: Meta | null = built(metadata);
  const reference: Reference | null = built(`${verify}/work.json`);
  const baked: Baked | null = built(`${verify}/baked.json`);
  if (!meta?.work || !reference || !baked) return it.skip("is as in the pipeline", () => {});
  const rig = new Rig(meta);
  const work = new Work(meta, rig, new Pulls(meta, rig));
  const holds = new Holds(meta, rig);
  const support = (hold: Hold | undefined, setup?: string) => {
    const props = (setup && meta.setups[setup].props) || [];
    return { held: holds.targets(hold ?? {}, props).filter((h) => h.target !== "pin") as Held[], props };
  };
  const off = (found: Record<string, number>, wanted: Record<string, number>) =>
    Object.entries(wanted).filter(([id, t]) => !(Math.abs(found[id] - t) < NEAR));

  it.each(Object.entries(reference.poses))("is as in the pipeline: %s", (name, wanted) => {
    const { rotations, rootTranslation, hold, setup }: Pose = meta.poses[name];
    const q = fromRotations(rig, rotations);
    const found = work.of(q, rig.world(q, rootTranslation), { ...support(hold, setup), stands: !hold });
    expect(off(found.work, wanted.work)).toEqual([]);
    expect(found.falls).toBe(wanted.falls);
    expect(found.needs).toBeCloseTo(wanted.needs, 2);
  });

  it.each(Object.entries(reference.clips))("is as in the pipeline while it moves: %s", (name, moments) => {
    const clip = baked.clips.find((c) => c.name === name)!;
    const course = new Course(work, {
      last: clip.frames - 1,
      loop: clip.loop,
      posed(frame) {
        const turns = Object.entries(clip.rotations).map(([joint, by]) => [joint, by[frame]]);
        const q = fromRotations(rig, Object.fromEntries(turns));
        return { q, world: rig.world(q, clip.rootTranslation[frame]) };
      },
      support(frame) {
        const hold = clip.holds?.filter((h) => h.time <= frame / 30 + 1e-6).at(-1)?.hold;
        return hold && !Object.keys(hold).length ? null : support(hold, clip.setup);
      },
    });
    for (const { time, work: wanted, falls, needs } of moments) {
      const found = course.moment(Math.round(time * 30));
      expect(off(found.work, wanted), `at ${time} s`).toEqual([]);
      expect(found.falls).toBe(falls);
      expect(found.needs).toBeCloseTo(needs, 2);
    }
  });
});
