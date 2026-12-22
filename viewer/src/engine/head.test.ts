import * as THREE from "three";
import { expect, it } from "vitest";
import type { Meta } from "./meta";
import { setHead, type Model } from "./model";

// The head with its face or the plain one: which faces of the full model's meshes are drawn.
const CELLS = 16;
const meta = {
  palette: { cells: CELLS },
  structures: [
    { id: "eye", cell: 3 },
    { id: "neck", cell: 4 },
  ],
  plainHead: { files: {}, layers: [], replaces: ["eye"] },
} as unknown as Meta;

// a mesh with one face for each cell
function layer(id: string, cells: number[]) {
  const geometry = new THREE.BufferGeometry();
  const uv = cells.flatMap((c) => Array<number[]>(3).fill([(c + 0.5) / CELLS, 0.5])).flat();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(cells.length * 9), 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geometry.setIndex(cells.flatMap((_, k) => [3 * k, 3 * k + 1, 3 * k + 2]));
  return [id, { id, mesh: new THREE.Mesh(geometry) }] as const;
}

it("leaves out the faces of what the plain head stands for, and draws them again with the face", () => {
  const model = { layers: Object.fromEntries([layer("muscles", [3, 4, 3]), layer("bones", [4]), layer("head", [3])]) };
  const drawn = () =>
    Object.fromEntries(
      Object.values(model.layers).map(({ id, mesh }) => [id, [...(mesh.geometry.index!.array as Uint16Array)]]),
    );
  const whole = drawn();
  setHead(model as unknown as Model, meta, "plain");
  expect(drawn()).toEqual({ ...whole, muscles: [3, 4, 5] }); // its own part, the head, stays whole
  setHead(model as unknown as Model, meta, "face");
  expect(drawn()).toEqual(whole);
});
