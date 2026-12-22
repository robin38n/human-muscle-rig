// The other side of a pose or clip (docs/INTEGRATION.md, "The other side"): its mirror image in the plane x = 0, between
// the body's sides. The skeleton at rest is its own mirror image, each joint its twin's, so the image is a pose too.
import * as THREE from "three";
import type { Meta, Pose, Use } from "./meta";
import type { JointWorld } from "./rings";

const ACROSS = new THREE.Matrix4().makeScale(-1, 1, 1);

/** What a body does as its mirror image does it, by the twins of its joints and structures. */
export class Mirror {
  readonly #joints: ReadonlyMap<string, string>;
  readonly #structures: ReadonlyMap<string, string>;

  constructor({ joints, structures }: Pick<Meta, "joints" | "structures">) {
    this.#joints = new Map(joints.map((j) => [j.name, j.mirror]));
    this.#structures = new Map(structures.map((s) => [s.id, s.mirror ?? s.id]));
  }

  /** Each joint turned as its twin was, seen in the mirror, and the root as far to the other side. */
  pose({ rotations, rootTranslation: [x, y, z] }: Pose): Pose {
    const seen = Object.entries(rotations).map(([joint, [x, y, z, w]]) => [this.#joints.get(joint), [x, -y, -z, w]]);
    return { rotations: Object.fromEntries(seen), rootTranslation: [-x, y, z] };
  }

  /** The twins of the structures in use, each as hard. */
  use(use: Use): Use {
    const twins = (ids: Record<string, number>) =>
      Object.fromEntries(Object.entries(ids).map(([id, t]) => [this.#structures.get(id) ?? id, t]));
    return Object.fromEntries(Object.entries(use).map(([role, ids]) => [role, twins(ids)]));
  }

  /** Where the joints of the mirror image of the figure in `world` are. */
  world(world: JointWorld): JointWorld {
    return (joint) =>
      ACROSS.clone()
        .multiply(world(this.#joints.get(joint)!))
        .multiply(ACROSS);
  }
}
