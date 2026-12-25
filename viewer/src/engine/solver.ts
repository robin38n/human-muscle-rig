// Joint handles and the drag solver: a dragged handle moves towards the pointer by changing only the
// named rotations listed for it, each kept inside its range.
import * as THREE from "three";
import { solveLinear } from "./algebra";
import type { Together } from "./limits";
import type { Vec3 } from "./meta";
import type { Angles, Rig } from "./rig";

export interface DofRef {
  joint: string;
  dof: string;
}

export interface Handle {
  id: string;
  part: string; // label key: head, wrist, …
  side?: "r" | "l";
  joint: string; // the handle sits on this joint …
  offset?: Vec3; // … moved by this much in the joint's frame
  drag: DofRef[]; // rotations a drag may change
  box: DofRef[]; // rotations the joint box lists
  grip: string[]; // finger joints the grip slider closes
}

const refs = (joints: string[], dofs: string[]) => joints.flatMap((joint) => dofs.map((dof) => ({ joint, dof })));
const BEND = ["flexion", "side_bend"];
const AXIAL = ["flexion", "side_bend", "rotation"];

/** The handles that exist on this rig; rotations the rig does not have are left out. */
export function handles(rig: Rig): Handle[] {
  const spec: Omit<Handle, "grip">[] = [
    {
      id: "head",
      part: "head",
      joint: "head",
      offset: [0, 0.1, 0.02],
      drag: refs(["neck_01", "neck_02", "head"], BEND),
      box: refs(["head"], AXIAL),
    },
    {
      id: "neck",
      part: "neck",
      joint: "neck_01",
      drag: refs(["spine_04", "spine_05"], BEND),
      box: refs(["neck_01"], AXIAL),
    },
    {
      id: "chest",
      part: "chest",
      joint: "spine_05",
      drag: refs(["spine_01", "spine_02", "spine_03", "spine_04"], BEND),
      box: refs(["spine_05"], AXIAL),
    },
    {
      id: "pelvis",
      part: "pelvis",
      joint: "pelvis",
      drag: [],
      box: [...refs(["pelvis"], AXIAL), ...refs(["root"], AXIAL)],
    },
  ];
  for (const side of ["r", "l"] as const) {
    const s = (joint: string) => `${joint}_${side}`;
    spec.push(
      {
        id: s("shoulder"),
        part: "shoulder",
        side,
        joint: s("upper_arm"),
        drag: [...refs([s("scapula")], ["protraction"]), ...refs([s("shoulder")], ["elevation"])],
        box: refs([s("upper_arm")], ["flexion", "abduction", "horizontal", "rotation"]),
      },
      {
        id: s("elbow"),
        part: "elbow",
        side,
        joint: s("forearm"),
        drag: refs([s("upper_arm")], ["flexion", "abduction"]),
        box: refs([s("forearm")], ["flexion"]),
      },
      {
        id: s("wrist"),
        part: "wrist",
        side,
        joint: s("hand"),
        drag: [...refs([s("upper_arm")], ["flexion", "abduction"]), ...refs([s("forearm")], ["flexion"])],
        box: [...refs([s("hand")], ["flexion", "deviation"]), ...refs([s("radius")], ["supination"])],
      },
      {
        id: s("hip"),
        part: "hip",
        side,
        joint: s("thigh"),
        drag: [],
        box: refs([s("thigh")], ["flexion", "abduction", "rotation"]),
      },
      {
        id: s("knee"),
        part: "knee",
        side,
        joint: s("shin"),
        drag: refs([s("thigh")], ["flexion", "abduction"]),
        box: refs([s("shin")], ["flexion", "rotation"]), // no drag turns the shin about its length: only its slider
      },
      {
        id: s("ankle"),
        part: "ankle",
        side,
        joint: s("foot"),
        drag: [...refs([s("thigh")], ["flexion", "abduction"]), ...refs([s("shin")], ["flexion"])],
        box: refs([s("foot")], ["dorsiflexion", "inversion"]),
      },
      {
        id: s("toes"),
        part: "toes",
        side,
        joint: s("toes"),
        drag: refs([s("foot")], ["dorsiflexion", "inversion"]),
        box: refs([s("toes")], ["extension"]),
      },
    );
  }
  const exists = (r: DofRef) => rig.joints[rig.index.get(r.joint) ?? -1]?.dof.some(([name]) => name === r.dof);
  return spec
    .filter((h) => rig.index.has(h.joint))
    .map((h) => ({
      ...h,
      drag: h.drag.filter(exists),
      box: h.box.filter(exists),
      grip:
        h.part === "wrist"
          ? ["index", "middle", "ring", "little"]
              .flatMap((f) => [`${f}_01`, `${f}_02`, `${f}_03`])
              .concat(["thumb_01", "thumb_02", "thumb_03"])
              .map((f) => `${f}_${h.side}`)
              .filter((f) => rig.index.has(f))
          : [],
    }));
}

/** World position of a handle for the given local rotations. */
export function handlePoint(rig: Rig, world: ReturnType<Rig["world"]>, handle: Handle): THREE.Vector3 {
  const j = rig.index.get(handle.joint)!;
  const point = world.position[j].clone();
  if (handle.offset) point.add(new THREE.Vector3(...handle.offset).applyQuaternion(world.rotation[j]));
  return point;
}

/** Deep copy of a set of angles. */
export const copyAngles = (angles: Angles): Angles =>
  Object.fromEntries(Object.entries(angles).map(([joint, a]) => [joint, { ...a }]));

/** Whether any of the rotations differs from what it is in `base`. */
export const differs = (angles: Angles, base: Angles, rotations: DofRef[]) =>
  rotations.some(({ joint, dof }) => Math.abs((angles[joint]?.[dof] ?? 0) - (base[joint]?.[dof] ?? 0)) > 1e-6);

/** The angles with the given rotations put back to what they are in `base`; with `body` an upper arm turns back along. */
export function restore(angles: Angles, base: Angles, rotations: DofRef[], body?: Together): Angles {
  const next = copyAngles(angles);
  for (const { joint, dof } of rotations) (next[joint] ??= {})[dof] = base[joint]?.[dof] ?? 0;
  for (const arm of body?.arms ?? []) {
    if (!rotations.some(({ joint, dof }) => joint === arm && dof !== "rotation")) continue;
    next[arm].rotation = body!.turnAlong(arm, angles, angles, next);
  }
  return next;
}

/** Joint world transforms of a pose given as angles: how a drag sees the figure. */
export type Posed = (angles: Angles) => ReturnType<Rig["world"]>;

const DAMPING = 0.003 ** 2; // (metres per degree)²

/** What a body can take, which a drag keeps to, and the angles it began with. */
export interface Kept {
  body: Together;
  start: Angles;
}

/**
 * A step of a drag kept to what a body can take: a raised arm turns as a body turns it, and what goes too far gives way
 * where the handle stays nearest to the pointer, so that a limb slides along the body. `columns`: by rotation of the
 * drag how it moves the handle, a degree times its weight.
 */
function kept(
  { body, start }: Kept,
  angles: Angles,
  tried: Angles,
  columns: { d: DofRef; weight: number; c: THREE.Vector3 }[],
): Angles {
  const arms = [...new Set(columns.map(({ d }) => d.joint))].filter((joint) => body.arms.includes(joint));
  const next = copyAngles(tried);
  for (const arm of arms) (next[arm] ??= {}).rotation = body.turnAlong(arm, start, angles, next);
  const moves = columns.map(({ c }, i) => columns.map((k, j) => c.dot(k.c) + (i === j ? DAMPING : 0)));
  const ease = columns.map(({ weight }, i) =>
    solveLinear(
      moves,
      columns.map((_, j) => (i === j ? weight : 0)),
    ).map((v, j) => v * columns[j].weight),
  );
  const readily = 50 * Math.max(...ease.map((row, i) => row[i])); // the turn that goes along before all others
  const size = columns.length + arms.length;
  return body.yielded(
    angles,
    next,
    [
      ...columns.map(({ d }) => ({ joint: d.joint, dof: d.dof })),
      ...arms.map((joint) => ({ joint, dof: "rotation", rule: "arm_turn" })),
    ],
    Array.from({ length: size }, (_, i) =>
      Array.from({ length: size }, (_, j) => ease[i]?.[j] ?? (i === j ? readily : 0)),
    ),
  );
}

/**
 * Angles that bring the handle as close to `target` as the rotations allow (damped least squares).
 * Rotations beyond their easy range move reluctantly, so a reach is shared out the way a body does it.
 * The root stays at `rootTranslation`, unless `posed` places the figure (by its holds, engine/holds.ts).
 * With `limits` every step stays within what a body can take, or no farther outside than `angles` lie.
 */
export function drag(
  rig: Rig,
  angles: Angles,
  rootTranslation: Vec3,
  handle: Handle,
  target: THREE.Vector3,
  iterations = 16,
  posed: Posed = (a) => rig.world(rig.solve(a), rootTranslation),
  limits?: Kept,
): Angles {
  let next = copyAngles(angles);
  const dofs = handle.drag.map((d) => ({ ...d, j: rig.index.get(d.joint)! }));
  if (!dofs.length) return next;
  const get = (d: DofRef) => next[d.joint]?.[d.dof] ?? 0;
  const set = (d: DofRef, v: number) => ((next[d.joint] ??= {})[d.dof] = v);
  const point = () => handlePoint(rig, posed(next), handle);
  const H = 0.25; // degrees, for the numerical derivative

  for (let iter = 0; iter < iterations; iter++) {
    const p = point();
    const error = target.clone().sub(p);
    if (error.length() < 5e-4) break;
    const columns = dofs.map((d) => {
      const v = get(d);
      const [lo, hi] = rig.easy(d.j, d.dof);
      const weight = v < lo || v > hi ? 0.3 : 1;
      set(d, v + H);
      const moved = point().sub(p).divideScalar(H).multiplyScalar(weight);
      set(d, v);
      return { d, weight, c: moved };
    });
    // Δθ = W Jᵀ (J W² Jᵀ + λ² I)⁻¹ e, with the weights already in the columns
    const A = [0, 1, 2].map((r) =>
      [0, 1, 2].map(
        (k) => columns.reduce((s, { c }) => s + c.getComponent(r) * c.getComponent(k), 0) + (r === k ? DAMPING : 0),
      ),
    );
    const y = new THREE.Vector3(...solveLinear(A, [error.x, error.y, error.z]));
    for (const { d, weight, c } of columns) {
      const step = THREE.MathUtils.clamp(weight * c.dot(y), -15, 15);
      const [lo, hi] = rig.limit(rig.index.get(d.joint)!, d.dof);
      set(d, THREE.MathUtils.clamp(get(d) + step, lo, hi));
    }
    if (limits) next = kept(limits, angles, next, columns);
  }
  return next;
}

/** How far the fingers of a hand are closed, 0 (open) to 1 (fist). */
export function gripOf(rig: Rig, angles: Angles, fingers: string[]): number {
  if (!fingers.length) return 0;
  const share = fingers.map((f) => {
    const hi = rig.limit(rig.index.get(f)!, "flexion")[1];
    return Math.max(0, angles[f]?.flexion ?? 0) / hi;
  });
  return share.reduce((s, v) => s + v, 0) / share.length;
}

/** Close the fingers to `grip` of their range. */
export function setGrip(rig: Rig, angles: Angles, fingers: string[], grip: number): Angles {
  const next = copyAngles(angles);
  for (const f of fingers) (next[f] ??= {}).flexion = grip * rig.limit(rig.index.get(f)!, "flexion")[1];
  return next;
}
