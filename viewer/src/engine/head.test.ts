import * as THREE from "three";
import { expect, it } from "vitest";
import type { Head, Meta } from "./meta";
import { deepCells, leaveOut, type Model } from "./model";

// The head with its face, cropped or the plain one, and structures taken away: which faces of the full model's meshes are
// drawn, and which structures lie deep.
const CELLS = 16;
const meta = {
  palette: { cells: CELLS },
  structures: [
    { id: "head", cell: 2 },
    { id: "eye", cell: 3, part: "face_shell" },
    { id: "neck", cell: 4 },
    { id: "hair", cell: 5 },
    { id: "eyelashes", cell: 6 },
  ],
  face: { files: {}, layers: [], replaces: ["head"] },
  cover: { files: {}, layers: [{ id: "hair" }, { id: "head_skin", replaces: ["hair", "eyelashes"] }] },
} as unknown as Meta;

// a mesh with one face for each cell, in that shade
function layer(id: string, cells: number[], shade = 0.5) {
  const geometry = new THREE.BufferGeometry();
  const uv = cells.flatMap((c) => Array<number[]>(3).fill([(c + 0.5) / CELLS, shade])).flat();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(cells.length * 9), 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  geometry.setIndex(cells.flatMap((_, k) => [3 * k, 3 * k + 1, 3 * k + 2]));
  return [id, { id, mesh: new THREE.Mesh(geometry) }] as const;
}

it("leaves out the head that is not chosen and what is hidden, and draws them again", () => {
  const model = { layers: Object.fromEntries([layer("muscles", [3, 4, 3]), layer("bones", [4]), layer("shell", [2])]) };
  const drawn = () =>
    Object.fromEntries(
      Object.values(model.layers).map(({ id, mesh }) => [id, [...(mesh.geometry.index!.array as Uint16Array)]]),
    );
  const whole = drawn();
  const without = (head: Head, hidden: number[] = []) =>
    leaveOut(model as unknown as Model, meta, head, new Set(hidden));
  without("plain");
  expect(drawn()).toEqual({ ...whole, muscles: [3, 4, 5] });
  without("plain", [4]);
  expect(drawn()).toEqual({ ...whole, muscles: [], bones: [] });
  without("face", [4]);
  expect(drawn()).toEqual({ muscles: [0, 1, 2, 6, 7, 8], bones: [], shell: [] });
  without("face");
  expect(drawn()).toEqual({ ...whole, shell: [] });
});

it("finds what lies deep by the shade baked into it", () => {
  const model = { layers: Object.fromEntries([layer("muscles", [3, 4], 0.1), layer("bones", [4], 0.9)]) };
  expect([...deepCells(model as unknown as Model, meta)]).toEqual([3]); // the other is dark on one side alone
});

it("leaves out the hair alone on the cropped head, not the lashes that lie in its part", () => {
  const { hair } = Object.fromEntries([layer("hair", [5, 6, 5])]);
  const model = { layers: { hair } } as unknown as Model;
  const drawn = () => [...(hair.mesh.geometry.index!.array as Uint16Array)];
  leaveOut(model, meta, "cropped");
  expect(drawn()).toEqual([3, 4, 5]);
  leaveOut(model, meta, "plain");
  expect(drawn()).toEqual([]);
  leaveOut(model, meta, "face");
  expect(drawn()).toHaveLength(9);
});
