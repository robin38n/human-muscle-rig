// Where a joint's handle is, the way the Joints tab tells it: how high above the floor, and along the
// floor how far to the figure's own left and front of the middle of the pelvis. All in metres.
import * as THREE from "three";
import type { Vec3 } from "./meta";
import type { Angles, Rig } from "./rig";
import { type Handle, type Kept, drag, handlePoint, restore } from "./solver";

export const AXES = ["height", "side", "front"] as const;
export type Axis = (typeof AXES)[number];

/** `side` counts towards the figure's left, `front` towards its front. */
export type Place = Record<Axis, number>;

type World = ReturnType<Rig["world"]>;

export interface Frame {
  origin: THREE.Vector3; // on the floor below the middle of the pelvis
  side: THREE.Vector3;
  front: THREE.Vector3;
}

const UP = new THREE.Vector3(0, 1, 0);

/**
 * The directions a place is measured in for a pelvis at `position` turned by `rotation`: both lie on the
 * floor, so a figure that is turned keeps its own left and front.
 */
export function bodyFrame(position: THREE.Vector3, rotation: THREE.Quaternion): Frame {
  const left = new THREE.Vector3(1, 0, 0).applyQuaternion(rotation);
  const ahead = new THREE.Vector3(0, 0, 1).applyQuaternion(rotation);
  let side: THREE.Vector3;
  let front: THREE.Vector3;
  if (Math.hypot(left.x, left.z) >= 0.5) {
    side = new THREE.Vector3(left.x, 0, left.z).normalize();
    front = new THREE.Vector3().crossVectors(side, UP);
    if (front.dot(ahead) < -0.5) front.negate(); // upside down: forward is still where the figure faces
  } else {
    // lying on one side, left points up or down: the front leads
    front = new THREE.Vector3(ahead.x, 0, ahead.z).normalize();
    side = new THREE.Vector3().crossVectors(UP, front);
  }
  return { origin: new THREE.Vector3(position.x, 0, position.z), side, front };
}

const frameOf = (rig: Rig, world: World) => {
  const pelvis = rig.index.get("pelvis") ?? 0;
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

/** Where the handle is in the posed figure. */
export function placeOf(rig: Rig, world: World, handle: Handle): Place {
  return toPlace(frameOf(rig, world), handlePoint(rig, world, handle));
}

export interface Reach {
  pivot: number; // the topmost joint a drag turns
  radius: number; // as far from it as the handle gets: the chain stretched out
  inner: number; // as near to it as the handle gets: the chain curled up as far as its joints bend
}

/** What a drag can do with the handle, from the bones between the joints it turns. Null for one that only turns. */
export function reach(rig: Rig, handle: Handle): Reach | null {
  const bones: { length: number; bend: number }[] = []; // from the handle up; `bend` is that of the joint it starts at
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
  // curled up by a share of what every joint below the pivot allows, all to one side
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

/** How far the handle's place can go on each axis: its reach around the pivot, and not below the floor. */
export function placeRange(rig: Rig, world: World, handle: Handle): Record<Axis, [number, number]> | null {
  const chain = reach(rig, handle);
  if (!chain) return null;
  const centre = centreOf(rig, world, chain);
  const around = (v: number): [number, number] => [v - chain.radius, v + chain.radius];
  const [low, high] = around(centre.height);
  return { height: [Math.max(0, low), Math.max(0, high)], side: around(centre.side), front: around(centre.front) };
}

// When one axis is set, one of the other two is kept and the third gives way: a limb that is raised swings
// forward or back, one that is moved sideways, forward or back rises or sinks.
const KEEP: Record<Axis, Axis> = { height: "side", side: "front", front: "side" };
const GIVE: Record<Axis, Axis> = { height: "front", side: "height", front: "height" };

/**
 * The place to aim for when one axis is asked to be `value` and the others should stay as in `from`. The
 * axis asked for comes first: within the reach around `centre`, the others give way as far as it takes.
 */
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
  // a handle that has to give way and is not clearly on one side of the pivot goes forward, or stays below it
  const sign = Math.abs(given) > 0.1 * radius ? Math.sign(given) : give === "front" ? 1 : -1;
  const gives = size === Math.abs(given) ? given : sign * size;
  return { ...from, [axis]: centre[axis] + along, [keep]: centre[keep] + kept, [give]: centre[give] + gives };
}

/** Whether two lengths differ by more than the drag solver's tolerance. */
export const apart = (a: number, b: number) => Math.abs(a - b) > 1e-3;

/**
 * Angles that bring one axis of the handle's place to `value` as far as its rotations allow: a drag to the
 * point `aimFor` names. `from` is where the handle was when this began, which the other axes return to
 * as soon as the chain lets them.
 */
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
  // twice: a raised arm takes its shoulder along, and the reach is measured from there
  for (let pass = 0; pass < 2; pass++) {
    const world = rig.world(rig.solve(next), rootTranslation);
    const place = aimFor(centreOf(rig, world, chain), chain, from, axis, value);
    next = drag(rig, next, rootTranslation, handle, fromPlace(frameOf(rig, world), place), 40, undefined, limits);
  }
  return next;
}

/**
 * Angles that put one axis of the handle's place back to where it was in the pose `start`, as far as the
 * rotations allow. Where the rotations it had then lead there, they are the way back: exactly, and also
 * to a limb stretched out, which the solver only comes close to.
 */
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
  const NEAR = 0.005; // half a centimetre: what a readout in centimetres cannot tell apart
  if (AXES.every((a) => Math.abs(there[a] - (a === axis ? then : now[a])) <= NEAR)) return asThen;
  return moveAxis(rig, angles, rootTranslation, handle, now, axis, then, limits);
}
