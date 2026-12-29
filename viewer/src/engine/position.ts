import * as THREE from "three";
import type { Vec3 } from "./meta";
import type { Angles, Rig } from "./rig";
import { type Handle, type Kept, drag, handlePoint, restore } from "./solver";

export const AXES = ["height", "side", "front"] as const;
export type Axis = (typeof AXES)[number];

export type Place = Record<Axis, number>;

type World = ReturnType<Rig["world"]>;

export interface Frame {
  origin: THREE.Vector3;
  side: THREE.Vector3;
  front: THREE.Vector3;
}

const UP = new THREE.Vector3(0, 1, 0);

export function bodyFrame(position: THREE.Vector3, rotation: THREE.Quaternion): Frame {
  const left = new THREE.Vector3(1, 0, 0).applyQuaternion(rotation);
  const ahead = new THREE.Vector3(0, 0, 1).applyQuaternion(rotation);
  let side: THREE.Vector3;
  let front: THREE.Vector3;
  if (Math.hypot(left.x, left.z) >= 0.5) {
    side = new THREE.Vector3(left.x, 0, left.z).normalize();
    front = new THREE.Vector3().crossVectors(side, UP);
    if (front.dot(ahead) < -0.5) front.negate();
  } else {
    front = new THREE.Vector3(ahead.x, 0, ahead.z).normalize();
    side = new THREE.Vector3().crossVectors(UP, front);
  }
  return { origin: new THREE.Vector3(position.x, 0, position.z), side, front };
}

const frameOf = (rig: Rig, world: World) => {
  const pelvis = rig.index.get("pelvis")!;
  return bodyFrame(world.position[pelvis], world.rotation[pelvis]);
};

export function toPlace(frame: Frame, point: THREE.Vector3): Place {
  const d = point.clone().sub(frame.origin);
  return { height: point.y, side: d.dot(frame.side), front: d.dot(frame.front) };
}

export function fromPlace(frame: Frame, place: Place): THREE.Vector3 {
  return frame.origin
    .clone()
    .addScaledVector(frame.side, place.side)
    .addScaledVector(frame.front, place.front)
    .setY(place.height);
}

export function placeOf(rig: Rig, world: World, handle: Handle): Place {
  return toPlace(frameOf(rig, world), handlePoint(rig, world, handle));
}

export interface Reach {
  pivot: number;
  radius: number;
  inner: number;
}

export function reach(rig: Rig, handle: Handle): Reach | null {
  const bones: { length: number; bend: number }[] = [];
  let pivot = -1;
  let end = rig.joints[rig.index.get(handle.joint)!].position.clone();
  if (handle.offset) end.add(new THREE.Vector3(...handle.offset));
  for (let j = rig.index.get(handle.joint)!; j >= 0; j = rig.joints[j].parent) {
    const turns = handle.drag.filter((d) => rig.index.get(d.joint) === j);
    if (!turns.length) continue;
    const bend = Math.max(...turns.flatMap((d) => rig.limit(j, d.dof).map(Math.abs)));
    bones.push({ length: rig.joints[j].position.distanceTo(end), bend: THREE.MathUtils.degToRad(bend) });
    end = rig.joints[j].position;
    pivot = j;
  }
  if (pivot < 0) return null;
  bones.reverse();
  const curled = (share: number) => {
    let [x, y, turn] = [0, 0, 0];
    bones.forEach(({ length, bend }, i) => {
      if (i) turn += share * bend;
      x += length * Math.cos(turn);
      y += length * Math.sin(turn);
    });
    return Math.hypot(x, y);
  };
  const shares = Array.from({ length: 11 }, (_, i) => i / 10);
  return { pivot, radius: curled(0), inner: Math.min(...shares.map(curled)) };
}

const centreOf = (rig: Rig, world: World, chain: Reach) => toPlace(frameOf(rig, world), world.position[chain.pivot]);

export function placeRange(rig: Rig, world: World, handle: Handle): Record<Axis, [number, number]> | null {
  const chain = reach(rig, handle);
  if (!chain) return null;
  const centre = centreOf(rig, world, chain);
  const around = (v: number): [number, number] => [v - chain.radius, v + chain.radius];
  const [low, high] = around(centre.height);
  return { height: [Math.max(0, low), Math.max(0, high)], side: around(centre.side), front: around(centre.front) };
}

const KEEP: Record<Axis, Axis> = { height: "side", side: "front", front: "side" };
const GIVE: Record<Axis, Axis> = { height: "front", side: "height", front: "height" };

export function aimFor(centre: Place, chain: Reach, from: Place, axis: Axis, value: number): Place {
  const { radius, inner } = chain;
  const [keep, give] = [KEEP[axis], GIVE[axis]];
  const across = (r: number, taken: number) => Math.sqrt(Math.max(0, r * r - taken * taken));
  const along = Math.min(radius, Math.max(-radius, value - centre[axis]));
  const kept = Math.min(across(radius, along), Math.max(-across(radius, along), from[keep] - centre[keep]));
  const given = from[give] - centre[give];
  const most = across(across(radius, along), kept);
  const least = across(across(inner, along), kept);
  const size = Math.min(most, Math.max(least, Math.abs(given)));
  const sign = Math.abs(given) > 0.1 * radius ? Math.sign(given) : give === "front" ? 1 : -1;
  const gives = size === Math.abs(given) ? given : sign * size;
  return { ...from, [axis]: centre[axis] + along, [keep]: centre[keep] + kept, [give]: centre[give] + gives };
}

export const apart = (a: number, b: number) => Math.abs(a - b) > 1e-3;

export function moveAxis(
  rig: Rig,
  angles: Angles,
  rootTranslation: Vec3,
  handle: Handle,
  from: Place,
  axis: Axis,
  value: number,
  limits?: Kept,
): Angles {
  const chain = reach(rig, handle);
  if (!chain) return angles;
  let next = angles;
  for (let pass = 0; pass < 2; pass++) {
    const world = rig.world(rig.solve(next), rootTranslation);
    const place = aimFor(centreOf(rig, world, chain), chain, from, axis, value);
    next = drag(rig, next, rootTranslation, handle, fromPlace(frameOf(rig, world), place), 40, undefined, limits);
  }
  return next;
}

export function moveBack(
  rig: Rig,
  angles: Angles,
  rootTranslation: Vec3,
  handle: Handle,
  axis: Axis,
  start: { angles: Angles; rootTranslation: Vec3 },
  limits?: Kept,
): Angles {
  const at = (a: Angles, root: Vec3) => placeOf(rig, rig.world(rig.solve(a), root), handle);
  const now = at(angles, rootTranslation);
  const then = at(start.angles, start.rootTranslation)[axis];
  const asThen = restore(angles, start.angles, handle.drag, limits?.body);
  const there = at(asThen, rootTranslation);
  const NEAR = 0.005;
  if (AXES.every((a) => Math.abs(there[a] - (a === axis ? then : now[a])) <= NEAR)) return asThen;
  return moveAxis(rig, angles, rootTranslation, handle, now, axis, then, limits);
}
