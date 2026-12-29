import * as THREE from "three";
import type { Meta } from "./meta";
import { type Model, placeAtRest } from "./model";
import type { Rig } from "./rig";

type World = ReturnType<Rig["world"]>;

const WAYS = [-1, 0, 1]
  .flatMap((x) => [-1, 0, 1].flatMap((y) => [-1, 0, 1].map((z) => new THREE.Vector3(x, y, z))))
  .filter((v) => v.lengthSq() > 0)
  .map((v) => v.normalize());
const BARE = 0.06;

const _v = new THREE.Vector3();

export class Outline {
  readonly #points: { joint: number; offset: THREE.Vector3 }[];

  constructor(points: { joint: number; offset: THREE.Vector3 }[]) {
    this.#points = points;
  }

  static of(model: Model, meta: Meta): Outline {
    const index = new Map(meta.joints.map((j, i) => [j.name, i]));
    const count = WAYS.length;
    const most = new Float64Array(meta.joints.length * count).fill(-Infinity);
    const farthest = new Map<number, THREE.Vector3>();
    const rest = meta.joints.map((j) => new THREE.Vector3(...j.position));
    model.scene.updateMatrixWorld(true);
    for (const { mesh, beside } of Object.values(model.layers)) {
      if (beside) continue;
      const { position, skinIndex, skinWeight } = mesh.geometry.attributes;
      const joints = mesh.skeleton.bones.map((b) => index.get(b.name)!);
      const place = placeAtRest(mesh);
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
    const points = new Map(
      [...farthest].map(([at, offset]) => {
        const joint = Math.floor(at / count);
        return [`${joint} ${offset.toArray()}`, { joint, offset }];
      }),
    );
    return new Outline([...points.values()]);
  }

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

  points({ rotation, position }: World): THREE.Vector3[] {
    return this.#points.map(({ joint, offset }) =>
      offset.clone().applyQuaternion(rotation[joint]).add(position[joint]),
    );
  }

  lowest({ rotation, position }: World): number {
    let low = Infinity;
    for (const { joint, offset } of this.#points) {
      const { x, y, z, w } = rotation[joint];
      const height =
        2 * (x * y + w * z) * offset.x + (1 - 2 * (x * x + z * z)) * offset.y + 2 * (y * z - w * x) * offset.z;
      low = Math.min(low, height + position[joint].y);
    }
    return low;
  }

  thickness(joint: number, along: THREE.Vector3): number {
    const line = new THREE.Line3(new THREE.Vector3(), along);
    let most = 0;
    for (const p of this.#points) {
      if (p.joint !== joint) continue;
      most = Math.max(most, line.closestPointToPoint(p.offset, true, _v).distanceTo(p.offset));
    }
    return most;
  }

  middle(joint: number): THREE.Vector3 | null {
    const own = this.#points.filter((p) => p.joint === joint);
    if (!own.length) return null;
    return new THREE.Box3().setFromPoints(own.map((p) => p.offset)).getCenter(new THREE.Vector3());
  }
}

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
