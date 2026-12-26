// Rings that hang on straps (docs/INTEGRATION.md, "Equipment"; pipeline/props.py `Prop.grip`, `Prop.held`): where a
// hold on a ring holds the hand, and where the ring and its strap are drawn, the ring turning with the hand that holds it.
import * as THREE from "three";
import type { Anchor, Hold, HoldTarget, PropSpec, Vec3 } from "./meta";

export const FPS = 30; // frames per second of a baked clip

/** A ring's strap as drawn: its width and thickness, metres. */
export const STRAP = { width: 0.038, thickness: 0.003 };

/** The nodes `ring` and `strap` under a ring's node (at the prop's `at`): local placement, the strap stretched along y. */
export interface RingParts {
  ring: { position: THREE.Vector3; quaternion: THREE.Quaternion };
  strap: { quaternion: THREE.Quaternion; stretch: number };
  /** The strap's lower end, on the ring, and its length as drawn. */
  end: THREE.Vector3;
  length: number;
}

/**
 * Where a ring is held when its strap is taut: the middle of its tube opposite the strap, `swing` metres (x, z) from
 * straight below `at`, as far from `at` as strap and ring reach when the ring leans `tilt` degrees off its strap.
 */
export function ringGrip(ring: PropSpec, swing: [number, number] = [0, 0], tilt = 0): Vec3 {
  const R = ring.radius!;
  const phi = (tilt * Math.PI) / 180;
  const side = ring.strap! ** 2 - (2 * R * Math.sin(phi)) ** 2;
  if (!(Math.abs(phi) < Math.PI / 2) || side <= 0) {
    throw new Error(`${ring.id}: a ring leans less than 90 degrees, and less than its strap allows`);
  }
  const reach = 2 * R * Math.cos(phi) + Math.sqrt(side);
  const [x, z] = swing;
  if (x * x + z * z >= reach * reach) {
    throw new Error(`${ring.id}: swung up to its strap's top; a strap holds a ring only below it`);
  }
  return [ring.at[0] + x, ring.at[1] - Math.sqrt(reach * reach - x * x - z * z), ring.at[2] + z];
}

type Ring = Extract<HoldTarget, { kind: "point" }>;

/**
 * Of the rings that move in frame `frame` of a clip, where each is held, by anchor (pipeline/anchors.py
 * `ring_targets`): a ring's entry with `from` (seconds) moves the ring from where the hold before it held it, from that
 * time to the hold's own, its swing (where its point lies from straight below `at`) and tilt eased as the keys ease
 * (u = s² (3 - 2s)), its point where its strap holds it taut. The frame a hold begins in has its rings there.
 */
export function ringTargets(holds: { time: number; hold: Hold }[], props: PropSpec[], frame: number, fps = FPS): Hold {
  const t = frame / fps;
  const out: Hold = {};
  for (const [k, entry] of holds.entries()) {
    for (const [name, e] of k ? Object.entries(entry.hold) : []) {
      if (e.kind !== "point" || e.from === undefined || t < e.from - 1e-9 || t > entry.time + 1e-9) continue;
      const ring = props.find((p) => p.id === e.prop)!;
      const was = holds[k - 1].hold[name] as Ring;
      const s = Math.min(1, Math.max(0, (t - e.from) / (entry.time - e.from)));
      const u = THREE.MathUtils.smoothstep(s, 0, 1);
      const swing = [0, 2].map((i) => (1 - u) * (was.point[i] - ring.at[i]) + u * (e.point[i] - ring.at[i]));
      const tilt = (1 - u) * was.tilt! + u * e.tilt!;
      out[name] = { kind: "point", prop: e.prop, point: ringGrip(ring, swing as [number, number], tilt), tilt };
    }
  }
  return out;
}

/** The hold of a clip in force at `time`, with each ring that moves then where it is (`ringTargets`). */
export function ringHold(holds: { time: number; hold: Hold }[], props: PropSpec[], time: number, fps = FPS) {
  const f = Math.round(time * fps);
  const now = holds.filter((h) => Math.round(h.time * fps) <= f).at(-1)?.hold;
  return now && { ...now, ...ringTargets(holds, props, f, fps) };
}

const basis = (x: THREE.Vector3, y: THREE.Vector3, z: THREE.Vector3) =>
  new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));

/** A ring as it hangs when nothing holds it: plumb below `at`, in the plane of y and z. */
export function hanging(ring: PropSpec): RingParts {
  const position = new THREE.Vector3(0, -(ring.strap! + ring.radius!), 0);
  const end = new THREE.Vector3(...ring.at).add(new THREE.Vector3(0, -ring.strap!, 0));
  return {
    ring: { position, quaternion: new THREE.Quaternion() },
    strap: { quaternion: new THREE.Quaternion(), stretch: 1 },
    end,
    length: ring.strap!,
  };
}

/**
 * A ring held at `grip` (world, the middle of its tube there) by a hand whose line is `along` and whose back faces
 * `back` (unit, world): its tube lies along the hand's line made square to the line from the grip to `at`, it leans
 * `tilt` degrees off that line about its tube towards the back of the hand, and the strap runs from `at` to the ring's
 * point opposite the grip.
 */
export function held(
  ring: PropSpec,
  grip: THREE.Vector3,
  along: THREE.Vector3,
  back: THREE.Vector3,
  tilt: number,
): RingParts {
  const top = new THREE.Vector3(...ring.at);
  const s = top.clone().sub(grip).normalize();
  const tangent = along.clone().addScaledVector(s, -along.dot(s));
  if (tangent.length() < 1e-6) throw new Error(`${ring.id}: the hand's line runs along the strap`);
  tangent.normalize();
  const k = new THREE.Vector3().crossVectors(s, tangent);
  if (k.dot(back) < 0) k.negate();
  const phi = (tilt * Math.PI) / 180;
  const up = s.multiplyScalar(Math.cos(phi)).addScaledVector(k, Math.sin(phi)); // from the grip to the ring's middle
  const end = grip.clone().addScaledVector(up, 2 * ring.radius!);
  const length = top.distanceTo(end);
  const alongStrap = top.clone().sub(end).divideScalar(length);
  return {
    ring: {
      position: grip.clone().addScaledVector(up, ring.radius!).sub(top),
      quaternion: basis(new THREE.Vector3().crossVectors(up, tangent), up, tangent),
    },
    strap: {
      quaternion: basis(new THREE.Vector3().crossVectors(alongStrap, tangent), alongStrap, tangent),
      stretch: length / ring.strap!,
    },
    end,
    length,
  };
}

/** World matrix of a joint by name, and an anchor of the metadata, to find where a hand holds its ring. */
export type JointWorld = (joint: string) => THREE.Matrix4;

/**
 * Every ring of `props` as `hold` (the metadata's form, or none) puts it: held by the hand of the anchor whose entry
 * names it (with `tilt`), else hanging. `world` gives the joints' world matrices of the figure as shown.
 */
export function ringsOf(
  props: PropSpec[],
  hold: Hold | null | undefined,
  anchors: Record<string, Anchor>,
  world: JointWorld,
): Map<string, RingParts> {
  const out = new Map<string, RingParts>();
  for (const prop of props) if (prop.kind === "ring") out.set(prop.id, hanging(prop));
  for (const [name, entry] of Object.entries(hold ?? {})) {
    if (entry.kind !== "point" || entry.tilt === undefined || !out.has(entry.prop)) continue;
    const anchor = anchors[name];
    if (!anchor?.joint || !anchor.along || !anchor.back) continue;
    const m = world(anchor.joint);
    const turn = new THREE.Matrix3().setFromMatrix4(m);
    const grip = new THREE.Vector3(...anchor.offset!).applyMatrix4(m);
    const along = new THREE.Vector3(...anchor.along).applyMatrix3(turn).normalize();
    const back = new THREE.Vector3(...anchor.back).applyMatrix3(turn).normalize();
    out.set(
      entry.prop,
      held(
        props.find((p) => p.id === entry.prop)!,
        grip,
        along,
        back,
        entry.tilt,
      ),
    );
  }
  return out;
}

/** Sets the nodes `ring` and `strap` under each ring's node of a setup's group to where `rings` puts them. */
export function placeRings(group: THREE.Object3D, rings: Map<string, RingParts>): void {
  for (const [id, parts] of rings) {
    const node = group.getObjectByName(id);
    const ring = node?.children.find((child) => child.name === "ring");
    const strap = node?.children.find((child) => child.name === "strap");
    if (!ring || !strap) continue;
    ring.position.copy(parts.ring.position);
    ring.quaternion.copy(parts.ring.quaternion);
    strap.position.set(0, 0, 0);
    strap.quaternion.copy(parts.strap.quaternion);
    strap.scale.set(1, parts.strap.stretch, 1);
  }
}
