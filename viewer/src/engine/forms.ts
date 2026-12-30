import * as THREE from "three";
import type { Layer, Quat, Shape } from "./meta";

interface Shaped {
  geometry: THREE.BufferGeometry;
  at: number[];
  vertices: Uint32Array;
  rest: Float32Array;
  moves: Float32Array;
}

const LEAST = 1e-7;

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

  get shares(): Record<string, number> {
    return Object.fromEntries(this.#shapes.flatMap((s) => s.names).map((name, k) => [name, this.#taken[k]]));
  }

  update(): boolean {
    const turns = (j: number) => this.#joints[j].map((bone) => bone.quaternion.toArray() as Quat);
    return this.#take(this.#shapes.flatMap((shape, j) => sharesOf(shape, turns(j))));
  }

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
    const shares = at.map((k) => this.#taken[k]);
    const count = shares.some(Boolean) ? shares.length : 0;
    for (let i = 0; i < vertices.length; i++) {
      const from = 6 * i;
      let x = rest[from],
        y = rest[from + 1],
        z = rest[from + 2];
      let u = rest[from + 3],
        v = rest[from + 4],
        w = rest[from + 5];
      for (let k = 0, offset = from * count; k < count; k++, offset += 6) {
        const share = shares[k];
        if (!share) continue;
        x += share * moves[offset];
        y += share * moves[offset + 1];
        z += share * moves[offset + 2];
        u += share * moves[offset + 3];
        v += share * moves[offset + 4];
        w += share * moves[offset + 5];
      }
      const to = 3 * vertices[i];
      P[to] = x;
      P[to + 1] = y;
      P[to + 2] = z;
      const size = Math.sqrt(u * u + v * v + w * w) || 1;
      N[to] = u / size;
      N[to + 1] = v / size;
      N[to + 2] = w / size;
    }
    position.needsUpdate = normal.needsUpdate = true;
  }
}

function unpacked(from: THREE.BufferAttribute | THREE.InterleavedBufferAttribute): THREE.BufferAttribute {
  const out = new Float32Array(3 * from.count);
  for (let i = 0; i < from.count; i++) out.set([from.getX(i), from.getY(i), from.getZ(i)], 3 * i);
  return new THREE.BufferAttribute(out, 3).setUsage(THREE.DynamicDrawUsage);
}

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
  const packed = (pairs: typeof all, scale: number) => {
    const out = new Float32Array(6 * vertices.length * pairs.length);
    let offset = 0;
    for (const v of vertices) {
      for (const [p, n] of pairs) {
        for (let c = 0; c < 3; c++) {
          out[offset + c] = p[3 * v + c] * scale;
          out[offset + 3 + c] = n[3 * v + c] * scale;
        }
        offset += 6;
      }
    }
    return out;
  };
  geometry.morphAttributes = {};
  geometry.morphTargetsRelative = false;
  mesh.morphTargetInfluences = undefined;
  mesh.morphTargetDictionary = undefined;
  const rest = packed([[position.array, normal.array]], 1);
  const moves = packed(all, mesh.userData.shapeScale ?? 1);
  return { geometry, at, vertices, rest, moves };
}
