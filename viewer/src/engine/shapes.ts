// The shapes of the equipment (engine/props.ts), corner for corner those of pipeline/props.py, about the prop's `at`. Their
// `uv` counts tiles of a foam's grain (engine/foam.ts).
import * as THREE from "three";
import { TILE } from "./foam";
import type { CylinderProp, Vec3 } from "./meta";

// metres
const SLOT = { long: 0.12, high: 0.034, under: 0.1, before: 0.0004 }; // a hand slot, its middle under the crate's top
const TAPE = 0.03; // the width of a line of tape
const AROUND = 32; // corners round a cylinder; a bent bar has half as many

type Corner = [position: Vec3, normal: Vec3, uv?: [number, number]];

/** Triangles made a net at a time. */
export class Net {
  #positions: number[] = [];
  #normals: number[] = [];
  #uvs: number[] = [];
  #faces: number[] = [];

  /**
   * A net of corners, its triangles facing the way from column to column crossed with the way from row to row; none
   * where corners meet, in the middle of a cap or on top of a dome.
   */
  add(rows: number, columns: number, corner: (row: number, column: number) => Corner) {
    const first = this.#positions.length / 3;
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < columns; j++) {
        const [position, normal, uv = [0, 0]] = corner(i, j);
        this.#positions.push(...position);
        this.#normals.push(...normal);
        this.#uvs.push(...uv);
      }
    for (let i = 0; i + 1 < rows; i++)
      for (let j = 0; j + 1 < columns; j++) {
        const a = first + i * columns + j;
        this.#face(a, a + 1, a + columns + 1);
        this.#face(a, a + columns + 1, a + columns);
      }
  }

  get empty(): boolean {
    return !this.#faces.length;
  }

  #face(...corners: [number, number, number]) {
    const [a, b, c] = corners.map((k) => new THREE.Vector3().fromArray(this.#positions, 3 * k));
    if (b.sub(a).cross(c.sub(a)).length() > 1e-12) this.#faces.push(...corners);
  }

  geometry(): THREE.BufferGeometry {
    const attribute = (values: number[], size: number) => new THREE.Float32BufferAttribute(values, size);
    return new THREE.BufferGeometry()
      .setAttribute("position", attribute(this.#positions, 3))
      .setAttribute("normal", attribute(this.#normals, 3))
      .setAttribute("uv", attribute(this.#uvs, 2))
      .setIndex(this.#faces);
  }
}

/** A box about `at`, its edges rounded by `edge` in two steps. */
export function block(net: Net, size: Vec3, edge: number, at: Vec3 = [0, 0, 0]) {
  const [side, slope] = edge
    ? [
        [-1, -1, 1, 1],
        [-1, 0, 0, 1],
      ]
    : [
        [-1, 1],
        [0, 0],
      ];
  for (const axis of [0, 1, 2])
    for (const sign of [1, -1]) {
      const [u, v] = sign > 0 ? [(axis + 2) % 3, (axis + 1) % 3] : [(axis + 1) % 3, (axis + 2) % 3];
      net.add(side.length, side.length, (i, j) => {
        const [corner, lean] = [new THREE.Vector3(), new THREE.Vector3()];
        corner.setComponent(axis, sign).setComponent(u, side[i]).setComponent(v, side[j]);
        const normal = lean.setComponent(axis, sign).setComponent(u, slope[i]).setComponent(v, slope[j]).normalize();
        const position = size.map(
          (s, k) => at[k] + corner.getComponent(k) * (s / 2 - edge) + edge * normal.getComponent(k),
        );
        return [position as Vec3, normal.toArray(), [position[u] / TILE, position[v] / TILE]];
      });
    }
}

/** A line of tape: a flat strip as long as its cylinder, its top along the cylinder's axis. */
export function tape({ axis, radius, length }: CylinderProp): Net {
  const net = new Net();
  block(net, axis === "x" ? [length, radius, TAPE] : [TAPE, radius, length], 0, [0, -radius / 2, 0]);
  return net;
}

/** The hand slot in the side of a crate that looks along x by `side`: a flat oblong just before it. */
export function slot(net: Net, [width, height]: Vec3, side: number) {
  const steps = 6;
  const { long, high, under, before } = SLOT;
  net.add(2, 2 * (steps + 1) + 1, (i, j) => {
    const end = j % (2 * (steps + 1)) <= steps ? 1 : -1;
    const turn = ((j % (steps + 1)) / steps - 0.5) * Math.PI;
    const rim = (i === 1) === side > 0 ? 1 : 0; // else the middle
    const y = (rim * end * high * Math.sin(turn)) / 2;
    const z = rim * end * ((long - high) / 2 + (high / 2) * Math.cos(turn));
    return [
      [side * (width / 2 + before), height / 2 - under + y, z],
      [side, 0, 0],
    ];
  });
}

// Built along x, turned onto the axis a cylinder lies along.
const onto = {
  x: ([x, y, z]: Vec3): Vec3 => [x, y, z],
  y: ([x, y, z]: Vec3): Vec3 => [z, x, y],
  z: ([x, y, z]: Vec3): Vec3 => [-z, y, x],
};

/**
 * A cylinder, the rims of its ends rounded by `edge` in two steps, a dome in six; the end that stands on the floor stays
 * flat, and a leg ends `bend` lower, where the bar's curve comes down.
 */
export function rod({ at, axis, radius, length, edge = 0, bend = 0 }: CylinderProp): Net {
  const net = new Net();
  const turn = onto[axis];
  const [R, half, down] = axis === "y" ? [radius, (length - bend) / 2, bend / 2] : [radius, length / 2, 0];
  const low = axis === "y" && at[1] - length / 2 <= 1e-6 ? 0 : edge;
  const repeats = Math.round((2 * Math.PI * R) / TILE) || 1; // of the grain, whole ones round the cylinder
  type Row = { x: number; r: number; lean: number; along?: number };
  const rim = (end: number, round: number): Row[] => {
    const steps = round && (round > 0.01 ? 6 : 2);
    return Array.from({ length: steps + 1 }, (_, k) => {
      const lean = steps && ((k / steps) * Math.PI) / 2;
      const [x, r] = [half - round * (1 - Math.sin(lean)), R - round * (1 - Math.cos(lean))];
      return { x: end * x, r, lean: end * lean, along: end * (half - round + round * lean) };
    });
  };
  const rows: Row[][] = [[...rim(-1, low).reverse(), ...rim(1, edge)]];
  if (low < R) rows.push([0, R - low].map((r) => ({ x: -half, r, lean: -Math.PI / 2 })));
  if (edge < R) rows.push([R - edge, 0].map((r) => ({ x: half, r, lean: Math.PI / 2 })));
  for (const part of rows)
    net.add(part.length, AROUND + 1, (i, j) => {
      const { x, r, lean, along } = part[i];
      const angle = (j / AROUND) * 2 * Math.PI;
      const [y, z] = [Math.cos(angle), Math.sin(angle)];
      const position = turn([x, r * y, r * z]);
      position[1] -= down;
      const uv = along === undefined ? [(r * y) / TILE, (r * z) / TILE] : [(j / AROUND) * repeats, along / TILE];
      return [position, turn([Math.sin(lean), Math.cos(lean) * y, Math.cos(lean) * z]), uv as [number, number]];
    });
  return net;
}

/** A bar from leg to leg whose ends turn down in a quarter circle, closed where it meets them. */
export function bow({ axis, radius, length, bend = 0 }: CylinderProp): Net {
  const net = new Net();
  const turn = onto[axis];
  const [steps, around] = [8, AROUND / 2];
  const rows = 2 * (steps + 1);
  // the middle of the bar at a row, and how far the outside of the bend leans from straight up there
  const middle = (i: number) => {
    const end = i <= steps ? -1 : 1;
    const lean = ((end < 0 ? steps - i : i - steps - 1) / steps) * (Math.PI / 2);
    return {
      x: end * (length / 2 - bend + bend * Math.sin(lean)),
      y: bend * (Math.cos(lean) - 1),
      lean: end * lean,
    };
  };
  const corner = (i: number, j: number, r: number): [Vec3, Vec3] => {
    const { x, y, lean } = middle(i);
    const angle = (j / around) * 2 * Math.PI;
    const away: Vec3 = [Math.sin(lean) * Math.cos(angle), Math.cos(lean) * Math.cos(angle), Math.sin(angle)];
    return [turn([x + r * away[0], y + r * away[1], r * away[2]]), turn(away)];
  };
  net.add(rows, around + 1, (i, j) => corner(i, j, radius));
  net.add(2, around + 1, (i, j) => [corner(0, j, i * radius)[0], [0, -1, 0]]);
  net.add(2, around + 1, (i, j) => [corner(rows - 1, j, (1 - i) * radius)[0], [0, -1, 0]]);
  return net;
}
