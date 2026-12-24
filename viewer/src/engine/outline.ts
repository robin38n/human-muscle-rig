// The figure's skin as some fifteen hundred points: of each joint those that stick out farthest, each way. They go with the
// joints as the skin does, near enough to tell whether a figure lies inside the picture or reaches through the floor, in
// the time a frame has.
import * as THREE from "three";
import type { Meta } from "./meta";
import type { Model } from "./model";
import type { Rig } from "./rig";

type World = ReturnType<Rig["world"]>;

/** Unit vectors all round: to the faces, edges and corners of a cube. */
const WAYS = [-1, 0, 1]
  .flatMap((x) => [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((z) => new THREE.Vector3(x, y, z))))
  .filter((v) => v.lengthSq() > 0)
  .map((v) => v.normalize());
const BARE = 0.06; // metres of flesh round a joint where there is no skin to measure

const _v = new THREE.Vector3();

export class Outline {
  /** Each point by the joint that carries it, and where it is from that joint at rest. */
  readonly #points: { joint: number; offset: THREE.Vector3 }[];

  constructor(points: { joint: number; offset: THREE.Vector3 }[]) {
    this.#points = points;
  }

  /** Of a model as it was loaded, standing at rest: every layer but the cover's. */
  static of(model: Model, meta: Meta): Outline {
    const index = new Map(meta.joints.map((j, i) => [j.name, i]));
    const count = WAYS.length;
    const most = new Float64Array(meta.joints.length * count).fill(-Infinity);
    const farthest = new Map<number, THREE.Vector3>(); // by joint and way
    const rest = meta.joints.map((j) => new THREE.Vector3(...j.position));
    model.scene.updateMatrixWorld(true);
    for (const { mesh, cover } of Object.values(model.layers)) {
      if (cover) continue;
      const { position, skinIndex, skinWeight } = mesh.geometry.attributes;
      const { bones, boneInverses } = mesh.skeleton;
      const joints = bones.map((b) => index.get(b.name)!);
      // at rest every bone takes a vertex to the same place
      const place = bones[0].matrixWorld.clone().multiply(boneInverses[0]).multiply(mesh.bindMatrix);
      for (let i = 0; i < position.count; i++) {
        let main = 0;
        for (let k = 1; k < 4; k++) if (skinWeight.getComponent(i, k) > skinWeight.getComponent(i, main)) main = k;
        const joint = joints[skinIndex.getComponent(i, main)];
        _v.fromBufferAttribute(position, i).applyMatrix4(place).sub(rest[joint]);
        for (let w = 0; w < count; w++) {
          const far = _v.dot(WAYS[w]);
          const at = joint * count + w;
          if (far <= most[at]) continue;
          most[at] = far;
          farthest.set(at, _v.clone());
        }
      }
    }
    // a corner sticks out more than one way
    const points = new Map(
      [...farthest].map(([at, offset]) => {
        const joint = Math.floor(at / count);
        return [`${joint} ${offset.toArray()}`, { joint, offset }];
      }),
    );
    return new Outline([...points.values()]);
  }

  /**
   * Where there is no model to measure: some flesh round every joint but the root, which lies on the floor between the
   * feet, and the places on the skin the metadata names.
   */
  static bare(meta: Meta): Outline {
    const index = new Map(meta.joints.map((j, i) => [j.name, i]));
    const round = WAYS.filter((v) => Math.abs(v.x) + Math.abs(v.y) + Math.abs(v.z) === 1);
    return new Outline([
      ...meta.joints.flatMap(({ parent }, joint) =>
        parent === null ? [] : round.map((v) => ({ joint, offset: v.clone().multiplyScalar(BARE) })),
      ),
      ...Object.values(meta.anchors).flatMap(({ joint, offset }) =>
        joint && offset ? [{ joint: index.get(joint)!, offset: new THREE.Vector3(...offset) }] : [],
      ),
    ]);
  }

  /** The points of a figure whose joints are at `world`. */
  points({ rotation, position }: World): THREE.Vector3[] {
    return this.#points.map(({ joint, offset }) =>
      offset.clone().applyQuaternion(rotation[joint]).add(position[joint]),
    );
  }

  /** How high the lowest of them is. */
  lowest({ rotation, position }: World): number {
    let low = Infinity;
    for (const { joint, offset } of this.#points) {
      const { x, y, z, w } = rotation[joint];
      // the height of the offset as the joint has turned it
      const height =
        2 * (x * y + w * z) * offset.x + (1 - 2 * (x * x + z * z)) * offset.y + 2 * (y * z - w * x) * offset.z;
      low = Math.min(low, height + position[joint].y);
    }
    return low;
  }

  /** How far the skin of a joint is from the line that leaves it by `along`, at most. */
  thickness(joint: number, along: THREE.Vector3): number {
    const line = new THREE.Line3(new THREE.Vector3(), along);
    let most = 0;
    for (const p of this.#points) {
      if (p.joint !== joint) continue;
      most = Math.max(most, line.closestPointToPoint(p.offset, true, _v).distanceTo(p.offset));
    }
    return most;
  }

  /** The middle of the points of a joint, from the joint; null where it has none. */
  middle(joint: number): THREE.Vector3 | null {
    const own = this.#points.filter((p) => p.joint === joint);
    if (!own.length) return null;
    return new THREE.Box3().setFromPoints(own.map((p) => p.offset)).getCenter(new THREE.Vector3());
  }
}

// Ways round a body that a camera may look from: all round at five heights, and from the top and the bottom.
const SIDES = [
  ...[-60, -30, 0, 30, 60].flatMap((height) =>
    Array.from({ length: 16 }, (_, i) => {
      const [el, az] = [THREE.MathUtils.degToRad(height), (i / 16) * 2 * Math.PI];
      return new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
    }),
  ),
  new THREE.Vector3(0, 1, 0),
  new THREE.Vector3(0, -1, 0),
];

/** What many points come to for the room they take: those that lie farthest out, each way. */
export class Extent {
  readonly #most = SIDES.map(() => -Infinity);
  readonly #farthest: THREE.Vector3[] = [];

  add(points: readonly THREE.Vector3[]): this {
    for (const p of points) {
      for (let k = 0; k < SIDES.length; k++) {
        const far = p.dot(SIDES[k]);
        if (far <= this.#most[k]) continue;
        this.#most[k] = far;
        this.#farthest[k] = p;
      }
    }
    return this;
  }

  get points(): THREE.Vector3[] {
    return [...new Set(this.#farthest)];
  }
}
