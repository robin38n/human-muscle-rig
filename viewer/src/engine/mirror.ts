import * as THREE from "three";
import type { Meta, Pose, Use } from "./meta";
import type { JointWorld } from "./rings";

const ACROSS = new THREE.Matrix4().makeScale(-1, 1, 1);

export class Mirror {
  readonly #joints: ReadonlyMap<string, string>;
  readonly #structures: ReadonlyMap<string, string>;

  constructor({ joints, structures }: Pick<Meta, "joints" | "structures">) {
    this.#joints = new Map(joints.map((j) => [j.name, j.mirror]));
    this.#structures = new Map(structures.map((s) => [s.id, s.mirror ?? s.id]));
  }

  pose({ rotations, rootTranslation: [x, y, z] }: Pose): Pose {
    const seen = Object.entries(rotations).map(([joint, [x, y, z, w]]) => [this.#joints.get(joint), [x, -y, -z, w]]);
    return { rotations: Object.fromEntries(seen), rootTranslation: [-x, y, z] };
  }

  use(use: Use): Use {
    const twins = (ids: Record<string, number>) =>
      Object.fromEntries(Object.entries(ids).map(([id, t]) => [this.#structures.get(id) ?? id, t]));
    return Object.fromEntries(Object.entries(use).map(([role, ids]) => [role, twins(ids)]));
  }

  world(world: JointWorld): JointWorld {
    return (joint) =>
      ACROSS.clone()
        .multiply(world(this.#joints.get(joint)!))
        .multiply(ACROSS);
  }
}
