import { existsSync, readFileSync } from "node:fs";
import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { DEGREES, METRES, degrees, meta, metres, quat, rounded, shipped } from "./built";
import { clipFrames } from "./clipframes";
import { FLOOR, type Skin, Holds, turned } from "./holds";
import { sample } from "./keys";
import type { Hold, HoldSpec, HoldTarget, PortsFile, PoseSpec, PropSpec, Quat, TargetSpec, Vec3 } from "./meta";
import { Rig, fromRotations } from "./rig";
import { bandsOf } from "./bands";
import { ringsOf } from "./rings";

const ports: PortsFile | null = shipped(meta?.files.ports);
const model = meta && new URL(`../../../unreleased/dist/${meta.files.glb}`, import.meta.url);
const glb = model && existsSync(model) ? readFileSync(model) : null;

const FACES: Record<string, [number, number]> = {
  top: [1, 1],
  bottom: [1, -1],
  left: [0, 1],
  right: [0, -1],
  front: [2, 1],
  back: [2, -1],
};
const worst = (a: THREE.Quaternion[], b: THREE.Quaternion[]) => Math.max(...a.map((q, j) => degrees(q, b[j])));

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
    const width = a.type === "MAT4" ? 16 : a.type === "VEC3" ? 3 : 4;
    const size = a.count * width * type.BYTES_PER_ELEMENT;
    const values = new type(new Uint8Array(data.subarray(start, start + size)).buffer);
    return a.normalized ? Float64Array.from(values, (v) => v / (a.componentType === 5123 ? 65535 : 255)) : values;
  };
  type Primitive = { attributes: Record<string, number>; extras: { layer: string } };
  // the layers in one mesh, then each part with shapes in its own
  const meshes: { name: string; primitives: Primitive[] }[] = gltf.meshes;
  return meshes.flatMap((mesh, i) => {
    const node = gltf.nodes.find((n: { mesh?: number }) => n.mesh === i);
    // At rest the joint translation cancels that of its inverse bind.
    const inverse = accessor(gltf.skins[node.skin].inverseBindMatrices);
    const bind = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().fromArray(inverse));
    return mesh.primitives.map(({ attributes, extras }) => {
      const positions = accessor(attributes.POSITION);
      const point = new THREE.Vector3();
      for (let k = 0; k < positions.length; k += 3)
        point.fromArray(positions, k).applyMatrix3(bind).toArray(positions, k);
      return {
        layer: i ? mesh.name : extras.layer,
        positions,
        joints: accessor(attributes.JOINTS_0),
        weights: accessor(attributes.WEIGHTS_0),
      };
    });
  });
}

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

const named = (name: string, rig: Rig, chains: Record<string, string[]>) =>
  chains[name] ?? (rig.index.has(name) ? [name] : [`${name}_r`, `${name}_l`]);

function targetOf(written: TargetSpec, props: PropSpec[]): HoldTarget {
  if (written.pin) return { kind: "pin" };
  const prop = written.prop!;
  if (prop === "floor") return { kind: "plane", prop, point: [0, 0, 0], normal: [0, 1, 0] };
  const p = props.find((candidate) => candidate.id === prop)!;
  const unit = (i: number, sign = 1) => [0, 1, 2].map((k) => (k === i ? sign : 0)) as Vec3;
  const along = (d: Vec3, s: number) => p.at.map((v, k) => v + s * d[k]) as Vec3;
  if (p.kind === "ring") {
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
      const { layer: id, positions, joints, weights } = primitives[layer.index];
      expect(id).toBe(layer.id);
      const runs = surfaces.floorRuns?.[id] ?? [];
      let next = 0;
      let offset = 0;
      for (let v = 0; v < surfaces.vertices[layer.id]; v++) {
        if (runs[next]?.[0] === v) offset = runs[next++][1] - v;
        if (!anchor && (v + offset) % surfaces.floorStep) continue;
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
    expect(out.positions.length / 3, name).toBe(surfaces.points[name]);
    taken.set(name, out);
    return out;
  };
  const holds = new Holds(meta!, rig, surface);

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
      const { lift = 0, reach, plumb, setup } = spec;
      const placed = holds.pose(q, pose.hold ?? {}, lift, reachOf(reach), plumb, props(setup));
      expect(degrees(placed.turn, quat(pose.turn)), name).toBeLessThan(DEGREES);
      expect(metres(placed.root, pose.rootTranslation), name).toBeLessThan(METRES);
      expect(worst(placed.rotations ?? turned(q, placed.turn), rotations(pose.rotations)), name).toBeLessThan(DEGREES);
    }
  });

  it("gives each clip's holds, legs that reach and keys placed by gravity from its keys", () => {
    for (const [name, clip] of Object.entries(clips)) {
      const spec = motion.clips![name];
      const timeline: { time: number; hold: Hold }[] = [];
      const reach: { time: number; reach: string[] }[] = [];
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
          if (!key.hold) {
            const kept = ([a, t]: [string, HoldTarget]): [string, HoldTarget] => [
              a,
              t.kind !== "body" && held[a]?.kind === "pin" ? held[a] : t,
            ];
            next = Object.fromEntries(Object.entries(next).map(kept));
          }
          const holding = Object.values(held).some((t) => t.kind !== "body");
          if (!holding && key.hold && pose.hold && Object.values(next).some((t) => t.kind === "pin")) {
            const own = holdOf(pose.hold, spec.setup);
            if (JSON.stringify(own) !== JSON.stringify(next)) timeline.push({ time: key.time, hold: own });
          }
          if (JSON.stringify(next) !== JSON.stringify(held)) {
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
          const names = key.letGo.flatMap((n) => (n in held ? [n] : [`${n}_r`, `${n}_l`]));
          held = Object.fromEntries(Object.entries(held).filter(([a]) => !names.includes(a)));
          timeline.push({ time: key.time, hold: held });
        }
      }
      expect(rounded(timeline), name).toEqual(clip.holds ?? []);
      expect(reach.some((r) => r.reach.length) ? reach : [], name).toEqual(clip.reach ?? []);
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
