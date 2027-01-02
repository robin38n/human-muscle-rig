import { describe, expect, it } from "vitest";
import { plus } from "./algebra";
import { built } from "./built";
import { type Held, Holds } from "./holds";
import type { Clip, Hold, Meta, Pose, PropSpec, Quat, Vec3 } from "./meta";
import { Pulls } from "./pulls";
import { Rig, fromRotations } from "./rig";
import { type Load, type Reel, Columns, Course, Work, shareLoad } from "./work";

describe("shareLoad", () => {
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
    expect(x[1] / x[0]).toBeCloseTo(Math.SQRT2, 1);
    expect(Math.abs(residual[0])).toBeLessThan(0.1);
  });

  it("lets nothing pull that would only add to the load", () => {
    const { x, residual } = shared(-8);
    expect([...x]).toEqual([0, 0, 0]);
    expect(residual[0]).toBeCloseTo(-8, 3);
  });
});

describe("a clip's course", () => {
  it.each([1, 2, 3, 4, 7, 30])("is looked at within its frames, the last one being %i", (last) => {
    const asked: number[] = [];
    const still = { q: [], world: {} } as unknown as ReturnType<Reel["posed"]>;
    const moment = { work: {}, falls: false, needs: 0, flies: false };
    const work = { of: () => moment, masses: () => [], lengths: () => new Float64Array(0), none: moment };
    const posed = (frame: number) => (asked.push(frame), still);
    const reel = { last, loop: false, posed, support: () => ({}) };
    expect(new Course(work as unknown as Work, reel).whole).toEqual(moment);
    expect(Math.min(...asked)).toBe(0);
    expect(Math.max(...asked)).toBeLessThanOrEqual(last);
  });
});

interface Baked {
  clips: (Clip & { frames: number; rotations: Record<string, Quat[]>; rootTranslation: Vec3[] })[];
}
interface Reference {
  poses: Record<string, { work: Record<string, number>; falls: boolean; needs: number }>;
  clips: Record<string, { time: number; work: Record<string, number>; falls: boolean; needs: number }[]>;
  loads: Record<string, Load[]>;
}

const NEAR = 0.003;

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
    const { rotations, rootTranslation, hold, setup }: Pose = meta.poses[name.replace(", loaded", "")];
    const [q, loads] = [fromRotations(rig, rotations), reference.loads[name]];
    const found = work.of(q, rig.world(q, rootTranslation), { ...support(hold, setup), stands: !hold, loads });
    expect(off(found.work, wanted.work)).toEqual([]);
    expect(found.falls).toBe(wanted.falls);
    expect(found.needs).toBeCloseTo(wanted.needs, 2);
  });

  it("works out a pose as before after one whose load is no number", () => {
    const { rotations, rootTranslation } = meta.poses.squat_stand;
    const q = fromRotations(rig, rotations);
    const [fresh, used] = [1, 2].map(() => new Work(meta, rig, new Pulls(meta, rig)));
    const at = [{ joint: "hand_r", offset: [0, 0, 0] as Vec3 }];
    const of = (own: Work, mass: number) =>
      own.of(q, rig.world(q, rootTranslation), { stands: true, loads: [{ at, mass }] });
    of(used, NaN);
    expect(of(used, 10)).toEqual(of(fresh, 10));
  });

  it("is not pushed by a wall at a place that has no skin of its own", () => {
    const { rotations, rootTranslation } = meta.poses.squat_stand;
    const q = fromRotations(rig, rotations);
    const world = rig.world(q, rootTranslation);
    const wall: PropSpec = { id: "wall", kind: "box", at: [0, 1, -1], size: [2, 2, 0.1] };
    const hold: Hold = { collar: { kind: "plane", prop: "wall", point: [0, 1, -0.95], normal: [0, 0, 1] } };
    const collars = new Holds({ ...meta, anchors: { collar: { region: ["clavicle_r"] } } }, rig);
    const held = collars.targets(hold, [wall]) as Held[];
    expect(work.of(q, world, { held, props: [wall], stands: true }).falls).toBe(false);
  });

  it.each(["x", "y"] as const)("lets a bar along %s push soles, and nobody hang from it by them", (along) => {
    const falls = (name: string) => {
      const { rotations, rootTranslation } = meta.poses[name];
      const q = fromRotations(rig, rotations);
      const world = rig.world(q, plus(rootTranslation, [0, 1, 0]));
      const [right, left] = ["ball_r", "ball_l"].map((sole) => holds.at(holds.anchors.get(sole)!, world));
      const point = right.add(left).divideScalar(2).toArray();
      const bar: PropSpec = { id: "bar", kind: "cylinder", axis: along, radius: 0.02, length: 1, at: point };
      const on = { kind: "line", prop: "bar", point, axis: [1, 0, 0] } as const;
      const held = holds.targets({ ball_r: on, ball_l: on } as unknown as Hold, [bar]) as Held[];
      return work.of(q, world, { held, props: [bar] }).falls;
    };
    expect([falls("squat_stand"), falls("handstand")]).toEqual([false, true]);
  });

  it("lets a body fall that lets go of its pole for half a second, and not for less", () => {
    const { rotations, rootTranslation, hold, setup } = meta.poses.human_flag;
    const q = fromRotations(rig, rotations);
    const posed = () => ({ q, world: rig.world(q, rootTranslation) });
    const falls = (from: number, to: number) => {
      const held = (frame: number) => (frame < from || frame > to ? support(hold, setup) : { stands: true });
      return new Course(work, { last: 60, loop: false, posed, support: held }).whole.falls;
    };
    expect([falls(61, 61), falls(27, 36), falls(27, 39)]).toEqual([false, false, true]);
  });

  it.each(Object.entries(reference.clips))("is as in the pipeline while it moves: %s", (name, moments) => {
    const clip = baked.clips.find((c) => c.name === name.replace(", loaded", ""))!;
    const course = new Course(work, {
      last: clip.frames - 1,
      loop: clip.loop,
      loads: () => reference.loads[name],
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
