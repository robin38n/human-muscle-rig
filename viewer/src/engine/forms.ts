import * as THREE from "three";
import type { Layer, Quat, Shape } from "./meta";

/** What of a part moves with its shapes: the vertices, and the move and the turn of the normal of each by every shape. */
interface Shaped {
  geometry: THREE.BufferGeometry;
  /** Where its shapes stand among all of them. */
  at: number[];
  vertices: Uint32Array;
  /** Position and normal of each of these at rest, six numbers. */
  rest: Float32Array;
  /** The same six for every shape, one after the other. */
  moves: Float32Array[];
}

const LEAST = 1e-7; // shares are kept as single precision after a pose is worked out

/**
 * How much of each of a region's shapes a pose takes, from the local rotations of its joints alone (docs/integration/shapes.md).
 * `turns`: x, y, z, w of each joint, in the order of `shape.joints`.
 */
export function sharesOf(shape: Shape, turns: ArrayLike<number>[]): number[] {
  const { poses, scale, width, offset, factors } = shape;
  const out = offset.slice();
  const turned = new Array<number>(turns.length);
  for (let r = 0; r < poses.length; r++) {
    const pose = poses[r];
    for (let j = 0; j < pose.length; j++) {
      const q = turns[j];
      const p = pose[j];
      turned[j] = 1 - (q[0] * p[0] + q[1] * p[1] + q[2] * p[2] + q[3] * p[3]) ** 2;
    }
    let weight = 0;
    for (let m = 0; m < scale.length; m++) {
      let far = width[m] * width[m];
      for (let j = 0; j < pose.length; j++) far += scale[m][j] * turned[j];
      weight += Math.sqrt(Math.max(far, 0));
    }
    for (let k = 0; k < out.length; k++) out[k] += weight * factors[r][k];
  }
  return out;
}

/**
 * The shapes of a model's parts (Meta.shapes), taken as the bones stand. The files hold them as morph targets; here they
 * are added to positions and normals before the graphics card gets them, as only a few thousand vertices move: so every
 * reader of a mesh finds the vertices where they are drawn, and no program has to be made anew.
 */
export class Forms {
  readonly #shapes: Shape[];
  readonly #joints: THREE.Bone[][];
  readonly #parts: Shaped[] = [];
  #taken: Float32Array;

  constructor(shapes: Shape[], layers: Layer[], meshes: Map<string, THREE.Mesh>, bones: Map<string, THREE.Bone>) {
    this.#shapes = shapes;
    this.#joints = shapes.map((shape) => shape.joints.map((name) => bones.get(name)!));
    const names = shapes.flatMap((shape) => shape.names);
    this.#taken = new Float32Array(names.length);
    for (const { id, shapes: own } of layers) {
      const mesh = meshes.get(id);
      if (own && mesh) this.#parts.push(taken(mesh, own.map((name) => names.indexOf(name)))); // prettier-ignore
    }
  }

  /** How much of each shape is taken now, by name. */
  get shares(): Record<string, number> {
    return Object.fromEntries(this.#shapes.flatMap((s) => s.names).map((name, k) => [name, this.#taken[k]]));
  }

  /** Moves the vertices to where the bones as they stand ask for them; whether any moved. */
  update(): boolean {
    const turns = (j: number) => this.#joints[j].map((bone) => bone.quaternion.toArray() as Quat);
    return this.#take(this.#shapes.flatMap((shape, j) => sharesOf(shape, turns(j))));
  }

  /** Puts the vertices back as without shapes, for what the pipeline works out without them; `update` moves them again. */
  still(): boolean {
    return this.#take(new Array(this.#taken.length).fill(0));
  }

  #take(shares: number[]): boolean {
    const changed = shares.map((share, k) => Math.abs(share - this.#taken[k]) > LEAST);
    if (!changed.includes(true)) return false;
    this.#taken = Float32Array.from(shares);
    for (const part of this.#parts) if (part.at.some((k) => changed[k])) this.#move(part);
    return true;
  }

  #move({ geometry, at, vertices, rest, moves }: Shaped) {
    const { position, normal } = geometry.attributes as Record<string, THREE.BufferAttribute>;
    const [P, N] = [position.array, normal.array];
    const some = at.map((k, i) => ({ share: this.#taken[k], move: moves[i] })).filter(({ share }) => share);
    for (let i = 0; i < vertices.length; i++) {
      const from = 6 * i;
      let [x, y, z] = [rest[from], rest[from + 1], rest[from + 2]];
      let [u, v, w] = [rest[from + 3], rest[from + 4], rest[from + 5]];
      for (const { share, move } of some) {
        x += share * move[from];
        y += share * move[from + 1];
        z += share * move[from + 2];
        u += share * move[from + 3];
        v += share * move[from + 4];
        w += share * move[from + 5];
      }
      const to = 3 * vertices[i];
      P[to] = x;
      P[to + 1] = y;
      P[to + 2] = z;
      const size = Math.hypot(u, v, w) || 1;
      N[to] = u / size;
      N[to + 1] = v / size;
      N[to + 2] = w / size;
    }
    position.needsUpdate = normal.needsUpdate = true;
  }
}

/** An attribute as plain numbers, whatever the file packed it into. */
function unpacked(from: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): THREE.BufferAttribute {
  const out = new Float32Array(3 * from.count);
  for (let i = 0; i < from.count; i++) out.set([from.getX(i), from.getY(i), from.getZ(i)], 3 * i);
  return new THREE.BufferAttribute(out, 3).setUsage(THREE.DynamicDrawUsage);
}

/** Takes the morph targets out of a mesh and gives it positions and normals that can be written. */
function taken(mesh: THREE.Mesh, at: number[]): Shaped {
  const { geometry } = mesh;
  const { position: moved = [], normal: turned = [] } = geometry.morphAttributes;
  const position = unpacked(geometry.attributes.position);
  const normal = unpacked(geometry.attributes.normal);
  geometry.setAttribute("position", position);
  geometry.setAttribute("normal", normal);
  const all = moved.map((attribute, k) => [unpacked(attribute).array, unpacked(turned[k]).array] as const);
  const vertices = Uint32Array.from({ length: position.count }, (_, i) => i).filter((i) =>
    all.some(([p, n]) => [0, 1, 2].some((c) => p[3 * i + c] || n[3 * i + c])),
  );
  const six = (p: ArrayLike<number>, n: ArrayLike<number>) => {
    const out = new Float32Array(6 * vertices.length);
    vertices.forEach((v, i) => {
      for (let c = 0; c < 3; c++) [out[6 * i + c], out[6 * i + 3 + c]] = [p[3 * v + c], n[3 * v + c]];
    });
    return out;
  };
  geometry.morphAttributes = {};
  geometry.morphTargetsRelative = false;
  mesh.morphTargetInfluences = undefined;
  mesh.morphTargetDictionary = undefined;
  // The compressed file puts part of the move in its keyed weight. Here the driver supplies the unscaled share.
  const scale = mesh.userData.shapeScale ?? 1;
  const moves = all.map(([p, n]) => six(p, n).map((v) => v * scale));
  return { geometry, at, vertices, rest: six(position.array, normal.array), moves };
}
