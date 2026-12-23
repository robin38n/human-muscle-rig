import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { clipFrames } from "./clipframes";
import { FLOOR, type Held, type Skin, Holds, turned } from "./holds";
import { sample } from "./keys";
import type { Hold, HoldSpec, HoldTarget, Meta, PortsFile, PoseSpec, PropSpec, Quat, TargetSpec, Vec3 } from "./meta";
import { type Angles, Rig, fromRotations } from "./rig";
import { bandsOf } from "./bands";
import { ringsOf } from "./rings";

// The reference data for ports (dist/human-muscle-rig.ports.json) met as a port meets it: from the release alone, each
// step fed with the file's value of the step before, so that a difference names the rule it lies in. The tests skip
// without the built files.
const read = (file: string) => {
  const url = new URL(file, import.meta.url);
  return existsSync(url) ? readFileSync(url) : null;
};
const parsed = (file: string) => JSON.parse(read(file)?.toString("utf8") ?? "null");
const meta: Meta | null = parsed("../../../unreleased/dist/human-muscle-rig.json");
const ports: PortsFile | null = meta?.files.ports ? parsed(`../../../unreleased/dist/${meta.files.ports}`) : null;
const glb = meta ? read(`../../../unreleased/dist/${meta.files.glb}`) : null;

const DEGREES = 0.01; // as holds.test.ts
const METRES = 1e-4;
const FACES: Record<string, [number, number]> = {
  top: [1, 1],
  bottom: [1, -1],
  left: [0, 1],
  right: [0, -1],
  front: [2, 1],
  back: [2, -1],
}; // a face of a box: the axis it looks along and the sign
const quat = (q: Quat) => new THREE.Quaternion(...q).normalize();
const degrees = (a: THREE.Quaternion, b: THREE.Quaternion) => THREE.MathUtils.radToDeg(a.angleTo(b));
const metres = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const worst = (a: THREE.Quaternion[], b: THREE.Quaternion[]) => Math.max(...a.map((q, j) => degrees(q, b[j])));
/** Numbers to 6 decimals, as the metadata writes them. */
const rounded = <T>(value: T): T =>
  JSON.parse(JSON.stringify(value), (_, v) => (typeof v === "number" ? +v.toFixed(6) : v));

/** Positions, joints and weights of the vertices of each primitive of a GLB's mesh, in the order of its primitives. */
function vertices(data: Buffer) {
  const length = data.readUInt32LE(12);
  const gltf = JSON.parse(data.subarray(20, 20 + length).toString("utf8"));
  const types: Record<number, Float32ArrayConstructor | Uint8ArrayConstructor | Uint16ArrayConstructor> = {
    5121: Uint8Array,
    5123: Uint16Array,
    5126: Float32Array,
  };
  const accessor = (index: number) => {
    const a = gltf.accessors[index];
    const view = gltf.bufferViews[a.bufferView];
    const type = types[a.componentType];
    const start = 28 + length + (view.byteOffset ?? 0) + (a.byteOffset ?? 0); // in the binary chunk
    const size = a.count * (a.type === "VEC3" ? 3 : 4) * type.BYTES_PER_ELEMENT;
    return new type(new Uint8Array(data.subarray(start, start + size)).buffer); // a copy, aligned for the type
  };
  return (gltf.meshes[0].primitives as { attributes: Record<string, number>; extras: { layer: string } }[]).map(
    ({ attributes, extras }) => ({
      layer: extras.layer,
      positions: accessor(attributes.POSITION),
      joints: accessor(attributes.JOINTS_0),
      weights: accessor(attributes.WEIGHTS_0),
    }),
  );
}

/** A pose of a motion file with its base filled in: each entry of the base applies unless the pose has one of the
 * same name, a joint, twins or chain in `angles` or `chains` replacing all the base gives that name. */
function based(name: string, poses: Record<string, PoseSpec>): PoseSpec {
  const { base, ...spec } = poses[name];
  if (!base) return spec;
  const under = based(base, poses);
  const named = new Set([...Object.keys(spec.angles ?? {}), ...Object.keys(spec.chains ?? {})]);
  const kept = <T>(section?: Record<string, T>) =>
    Object.fromEntries(Object.entries(section ?? {}).filter(([n]) => !named.has(n)));
  return {
    ...under,
    ...spec,
    angles: { ...kept(under.angles), ...spec.angles },
    chains: { ...kept(under.chains), ...spec.chains },
  };
}

/** The joints an entry of a pose names: a chain's, one joint, or both twins. */
const named = (name: string, rig: Rig, chains: Record<string, string[]>) =>
  chains[name] ?? (rig.index.has(name) ? [name] : [`${name}_r`, `${name}_l`]);

/** Degrees by joint and rotation, twins and chains spelled out; a joint given twice adds up. */
function spelled(spec: PoseSpec, rig: Rig, chains: Record<string, string[]>): Angles {
  const out: Angles = {};
  const add = (joint: string, rotation: string, value: number) => {
    out[joint] ??= {};
    out[joint][rotation] = (out[joint][rotation] ?? 0) + value;
  };
  for (const [name, rotations] of Object.entries(spec.angles ?? {})) {
    for (const joint of named(name, rig, chains)) for (const [r, v] of Object.entries(rotations)) add(joint, r, v);
  }
  for (const [name, rotations] of Object.entries(spec.chains ?? {})) {
    for (const [r, values] of Object.entries(rotations))
      named(name, rig, chains).forEach((j, k) => add(j, r, values[k]));
  }
  return out;
}

/** Where a target of a motion file holds its anchor, in the form of the metadata (docs/INTEGRATION.md). */
function targetOf(written: TargetSpec, props: PropSpec[]): HoldTarget {
  if (written.pin) return { kind: "pin" };
  const prop = written.prop!;
  if (prop === "floor") return { kind: "plane", prop, point: [0, 0, 0], normal: [0, 1, 0] };
  const p = props.find((candidate) => candidate.id === prop)!;
  const unit = (i: number, sign = 1) => [0, 1, 2].map((k) => (k === i ? sign : 0)) as Vec3;
  const along = (d: Vec3, s: number) => p.at.map((v, k) => v + s * d[k]) as Vec3;
  if (p.kind === "ring") {
    // as far below `at` as the taut strap and the leaning ring reach (docs/INTEGRATION.md "Equipment")
    const [x, z] = written.swing ?? [0, 0];
    const phi = ((written.tilt ?? 0) * Math.PI) / 180;
    const reach = 2 * p.radius * Math.cos(phi) + Math.sqrt(p.strap ** 2 - (2 * p.radius * Math.sin(phi)) ** 2);
    const point: Vec3 = [p.at[0] + x, p.at[1] - Math.sqrt(reach ** 2 - x * x - z * z), p.at[2] + z];
    return { kind: "point", prop, point, tilt: written.tilt ?? 0 };
  }
  if (p.kind === "cylinder") {
    const axis = unit("xyz".indexOf(p.axis));
    return written.at === undefined
      ? { kind: "line", prop, point: p.at, axis }
      : { kind: "point", prop, point: along(axis, written.at) };
  }
  if (p.kind !== "box") throw new Error(`${prop} holds nothing`);
  const [i, sign] = FACES[written.face ?? "top"];
  return { kind: "plane", prop, point: along(unit(i, sign), p.size[i] / 2), normal: unit(i, sign) };
}

describe.skipIf(!meta || !ports || !glb)("the reference data for ports", () => {
  if (!meta || !ports || !glb) return;
  const rig = new Rig(meta);
  const { motion, surfaces, poses, clips } = ports!;
  const written = motion.poses!;
  const chains = meta!.chains ?? {};
  const props = (setup?: string) => (setup ? motion.setups![setup].props : []);
  const holdOf = (spec: HoldSpec, setup?: string): Hold =>
    Object.fromEntries(
      Object.entries(spec).flatMap(([name, target]) =>
        (name in meta!.anchors ? [name] : [`${name}_r`, `${name}_l`]).map((a) => [a, targetOf(target, props(setup))]),
      ),
    );
  const reachOf = (legs: string[] = []) => legs.flatMap((name) => named(name, rig, chains));
  const rotations = (listed: Record<string, Quat>) => fromRotations(rig, listed);
  const frame = (listed: Record<string, Quat[]>, f: number) =>
    rig.joints.map((j) => (listed[j.name] ? quat(listed[j.name][f]) : new THREE.Quaternion()));

  // the surface points by the rule of the file, taken from the GLB and the metadata
  const primitives = vertices(glb!);
  const taken = new Map<string, Skin>();
  const surface = (name: string): Skin => {
    if (taken.has(name)) return taken.get(name)!;
    const anchor = name === FLOOR ? undefined : meta!.anchors[name];
    const region = new Set((anchor?.region ?? []).map((joint) => rig.index.get(joint)!));
    const at = anchor?.within
      ? rig.joints[rig.index.get(anchor.joint!)!].position.clone().add(new THREE.Vector3(...anchor.offset!))
      : null;
    const out = { positions: [] as number[], joints: [] as number[], weights: [] as number[] };
    for (const layer of meta!.layers) {
      const { positions, joints, weights } = primitives[layer.index];
      for (let v = 0; v < surfaces.vertices[layer.id]; v++) {
        if (!anchor && v % surfaces.floorStep) continue;
        if (anchor) {
          let held = 0;
          for (let k = 4 * v; k < 4 * v + 4; k++) if (region.has(joints[k])) held += weights[k];
          if (!(held > 0.5)) continue;
          const [x, y, z] = [0, 1, 2].map((k) => positions[3 * v + k]);
          if (at && Math.hypot(x - at.x, y - at.y, z - at.z) >= anchor.within!) continue;
        }
        out.positions.push(...positions.subarray(3 * v, 3 * v + 3));
        out.joints.push(...joints.subarray(4 * v, 4 * v + 4));
        out.weights.push(...weights.subarray(4 * v, 4 * v + 4));
      }
    }
    taken.set(name, out);
    return out;
  };
  const holds = new Holds(meta!, rig, surface);

  it("takes from the GLB as many surface points as the file counts", () => {
    expect(primitives.map((p) => p.layer)).toEqual(meta!.layers.map((layer) => layer.id));
    for (const [name, count] of Object.entries(surfaces.points)) {
      expect(surface(name).weights.length / 4, name).toBe(count);
    }
  });

  it("spells out twins, chains and base as the file does", () => {
    for (const [name, pose] of Object.entries(poses)) {
      const angles = spelled(based(name, written), rig, chains);
      expect(Object.keys(angles).sort(), name).toEqual(Object.keys(pose.angles).sort());
      for (const [joint, values] of Object.entries(pose.angles)) {
        expect(Object.keys(angles[joint]).sort(), `${name}: ${joint}`).toEqual(Object.keys(values).sort());
        for (const [r, v] of Object.entries(values))
          expect(angles[joint][r], `${name}: ${joint}.${r}`).toBeCloseTo(v, 6);
      }
    }
  });

  it("solves every pose's angles to the file's rotations", () => {
    for (const [name, pose] of Object.entries(poses)) {
      expect(worst(rig.solve(pose.angles), rotations(pose.solved)), name).toBeLessThan(DEGREES);
    }
  });

  it("writes every pose's hold in the metadata's form", () => {
    for (const [name, pose] of Object.entries(poses)) {
      const spec = based(name, written);
      const hold = spec.hold ? holdOf(spec.hold, spec.setup) : undefined;
      expect(hold === undefined, name).toBe(pose.hold === undefined);
      for (const [anchor, target] of Object.entries(pose.hold ?? {})) {
        expect(rounded(hold![anchor]), `${name}: ${anchor}`).toEqual(target);
      }
    }
  });

  it("draws the rings of a pose where its hands hold them, from its rotations (engine/rings.ts)", () => {
    const cases = Object.entries(poses).filter(([, pose]) => pose.rings);
    expect(cases.length).toBeGreaterThan(0);
    for (const [name, pose] of cases) {
      const world = rig.world(rotations(pose.rotations), pose.rootTranslation);
      const joint = (j: string) => {
        const i = rig.index.get(j)!;
        return new THREE.Matrix4().compose(world.position[i], world.rotation[i], new THREE.Vector3(1, 1, 1));
      };
      const drawn = ringsOf(props(pose.setup), pose.hold, meta!.anchors, joint);
      for (const [id, ref] of Object.entries(pose.rings!)) {
        const parts = drawn.get(id)!;
        expect(metres(parts.ring.position.toArray(), ref.ring.translation), `${name}: ${id}`).toBeLessThan(METRES);
        expect(degrees(parts.ring.quaternion, quat(ref.ring.rotation)), `${name}: ${id}`).toBeLessThan(DEGREES);
        expect(degrees(parts.strap.quaternion, quat(ref.strap.rotation)), `${name}: ${id}`).toBeLessThan(DEGREES);
        expect(parts.strap.stretch, `${name}: ${id}`).toBeCloseTo(ref.strap.stretch, 5);
      }
    }
  });

  it("draws the bands of a pose between their ends, from its rotations (engine/bands.ts)", () => {
    const cases = Object.entries(poses).filter(([, pose]) => pose.bands);
    expect(cases.length).toBeGreaterThan(0);
    for (const [name, pose] of cases) {
      const world = rig.world(rotations(pose.rotations), pose.rootTranslation);
      const joint = (j: string) => {
        const i = rig.index.get(j)!;
        return new THREE.Matrix4().compose(world.position[i], world.rotation[i], new THREE.Vector3(1, 1, 1));
      };
      const drawn = bandsOf(props(pose.setup), meta!.anchors, joint);
      for (const [id, ref] of Object.entries(pose.bands!)) {
        const parts = drawn.get(id)!;
        expect(parts.taut, `${name}: ${id}`).toBe(true);
        expect(metres(parts.end.toArray(), ref.to), `${name}: ${id}`).toBeLessThan(METRES);
        const from = props(pose.setup).find((p) => p.id === id)!.at;
        expect(metres(from, ref.from), `${name}: ${id}`).toBeLessThan(METRES);
        expect(parts.radius, `${name}: ${id}`).toBeCloseTo(ref.radius, 6);
      }
    }
  });

  it("places every pose from its solved rotations: the turn, the root translation, the legs that reach", () => {
    for (const [name, pose] of Object.entries(poses)) {
      const spec = based(name, written);
      const q = rotations(pose.solved);
      const placed = holds.pose(q, pose.hold ?? {}, spec.lift ?? 0, reachOf(spec.reach), spec.plumb);
      expect(degrees(placed.turn, quat(pose.turn)), name).toBeLessThan(DEGREES);
      expect(metres(placed.root, pose.rootTranslation), name).toBeLessThan(METRES);
      expect(worst(placed.rotations ?? turned(q, placed.turn), rotations(pose.rotations)), name).toBeLessThan(DEGREES);
    }
  });

  it("bends the legs that reach from the file's placement", () => {
    let bent = 0;
    for (const [name, pose] of Object.entries(poses)) {
      const q = turned(rotations(pose.solved), quat(pose.turn));
      const fixed = holds.targets(pose.hold ?? {}).filter((h): h is Held => h.target !== "pin");
      const legs = holds.limbs.legs(reachOf(based(name, written).reach), fixed, rig.world(q, pose.rootTranslation));
      if (!legs.length) continue;
      const { rotations: reached } = holds.limbs.bend(q, pose.rootTranslation, legs);
      expect(worst(reached, rotations(pose.rotations)), name).toBeLessThan(DEGREES);
      bent++;
    }
    expect(bent).toBeGreaterThan(0);
  });

  it("gives each clip's holds, legs that reach and keys placed by gravity from its keys", () => {
    for (const [name, clip] of Object.entries(clips)) {
      const spec = motion.clips![name];
      const timeline: { time: number; hold: Hold }[] = [];
      const reach: { time: number; reach: string[] }[] = [];
      // the keys that stop, each placed by gravity as written with it, else as its pose has it
      const stops = spec.keys
        .filter((key) => !key.pass)
        .map((key) => ({ time: key.time, plumb: !!(key.plumb ?? based(key.pose, written).plumb) }));
      expect(stops.some((stop) => stop.plumb) ? stops : [], name).toEqual(clip.plumb ?? []);
      let held: Hold = {};
      let now: string[] = [];
      for (const [k, key] of spec.keys.entries()) {
        const pose = based(key.pose, written);
        const hold = key.hold ?? pose.hold;
        if (hold) {
          let next = holdOf(hold, spec.setup);
          // a key that takes its pose's hold keeps the pins of the hold before
          if (!key.hold) {
            const kept = ([a, t]: [string, HoldTarget]): [string, HoldTarget] => [
              a,
              t.kind !== "body" && held[a]?.kind === "pin" ? held[a] : t,
            ];
            next = Object.fromEntries(Object.entries(next).map(kept));
          }
          // a key's own hold that pins and begins holding (the first key's, or the first after a flight) begins after
          // its pose's, which places the frame
          const holding = Object.values(held).some((t) => t.kind !== "body");
          if (!holding && key.hold && pose.hold && Object.values(next).some((t) => t.kind === "pin")) {
            const own = holdOf(pose.hold, spec.setup);
            if (JSON.stringify(own) !== JSON.stringify(next)) timeline.push({ time: key.time, hold: own });
          }
          if (JSON.stringify(next) !== JSON.stringify(held)) {
            // a ring the same hand holds at another place or tilt moves there from the key before
            const since = k ? spec.keys[k - 1].time : key.time;
            const moved = ([a, t]: [string, HoldTarget]): [string, HoldTarget] => {
              const was = held[a];
              const moves =
                t.kind === "point" &&
                t.tilt !== undefined &&
                was?.kind === "point" &&
                was.tilt !== undefined &&
                was.prop === t.prop &&
                JSON.stringify([was.point, was.tilt]) !== JSON.stringify([t.point, t.tilt]);
              return [a, moves ? { ...t, from: since } : t];
            };
            timeline.push({ time: key.time, hold: Object.fromEntries(Object.entries(next).map(moved)) });
          }
          held = next;
        }
        const legs = key.reach ?? pose.reach;
        if (legs) now = reachOf(legs);
        if (!reach.length || now.join() !== reach.at(-1)!.reach.join()) reach.push({ time: key.time, reach: now });
        if (key.letGo) {
          // let go from the key on; all of it, and the figure flies until a later key takes a hold
          const names = key.letGo.flatMap((n) => (n in held ? [n] : [`${n}_r`, `${n}_l`]));
          held = Object.fromEntries(Object.entries(held).filter(([a]) => !names.includes(a)));
          timeline.push({ time: key.time, hold: held });
        }
      }
      expect(rounded(timeline), name).toEqual(clip.holds ?? []);
      expect(reach.some((r) => r.reach.length) ? reach : [], name).toEqual(clip.reach ?? []);
    }
  });

  it("samples each key that stops on a frame to its pose's rotations and lift", () => {
    for (const [name, clip] of Object.entries(clips)) {
      for (const key of motion.clips![name].keys) {
        const f = key.time * clip.fps;
        if (key.pass || Math.abs(f - Math.round(f)) > 1e-9) continue;
        const where = `${name} at ${key.time} s`;
        expect(worst(frame(clip.sampled, Math.round(f)), rotations(poses[key.pose].solved)), where).toBeLessThan(
          DEGREES,
        );
        expect(clip.lift[Math.round(f)], where).toBeCloseTo(based(key.pose, written).lift ?? 0, 6);
      }
    }
  });

  it("samples every frame of every clip from its keys and their poses' solved rotations", () => {
    for (const [name, clip] of Object.entries(clips)) {
      const keys = motion.clips![name].keys;
      const keyPoses = Object.fromEntries(
        keys.map((key) => [
          key.pose,
          { rotations: rotations(poses[key.pose].solved), lift: based(key.pose, written).lift ?? 0 },
        ]),
      );
      const sampled = sample(keys, keyPoses, clip.fps, `clip ${name}`);
      expect(sampled.rotations.length, name).toBe(clip.frames);
      sampled.rotations.forEach((q, f) => {
        const where = `${name} frame ${f}`;
        expect(worst(q, frame(clip.sampled, f)), where).toBeLessThan(DEGREES);
        expect(sampled.lift[f], where).toBeCloseTo(clip.lift[f], 6);
      });
    }
  });

  it("places every frame of every clip from its sampled frames", () => {
    for (const [name, clip] of Object.entries(clips)) {
      const frames = [...Array(clip.frames).keys()].map((f) => frame(clip.sampled, f));
      const keys = motion.clips![name].keys.map((key) => key.time);
      const placed = [
        ...clipFrames(holds, {
          rotations: frames,
          holds: clip.holds ?? [],
          lift: clip.lift,
          fps: clip.fps,
          reach: clip.reach,
          keys,
          plumb: clip.plumb,
          props: props(clip.setup),
        }),
      ];
      placed.forEach(({ turn, root, rotations: bent }, f) => {
        const where = `${name} frame ${f}`;
        expect(degrees(turn, quat(clip.turns[f])), where).toBeLessThan(DEGREES);
        expect(metres(root, clip.rootTranslation[f]), where).toBeLessThan(METRES);
        expect(worst(bent ?? turned(frames[f], turn), frame(clip.rotations, f)), where).toBeLessThan(DEGREES);
      });
    }
  }, 120000);
});
