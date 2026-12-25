import * as THREE from "three";
import { expect, it } from "vitest";
import type { Head, Meta } from "./meta";
import { type Model, addBeside, besides, deepCells, leaveOut } from "./model";

// The head with its face or the plain one, and structures taken away: which faces of the full model's meshes are drawn,
// and which structures lie deep.
const CELLS = 16;
const meta = {
  palette: { cells: CELLS },
  structures: [
    { id: "eye", cell: 3 },
    { id: "neck", cell: 4 },
  ],
  plainHead: { files: {}, layers: [], replaces: ["eye"] },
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

it("leaves out the faces of what the plain head stands for or is hidden, and draws them again", () => {
  const model = { layers: Object.fromEntries([layer("muscles", [3, 4, 3]), layer("bones", [4]), layer("head", [3])]) };
  const drawn = () =>
    Object.fromEntries(
      Object.values(model.layers).map(({ id, mesh }) => [id, [...(mesh.geometry.index!.array as Uint16Array)]]),
    );
  const whole = drawn();
  const without = (head: Head, hidden: number[] = []) =>
    leaveOut(model as unknown as Model, meta, head, new Set(hidden));
  without("plain");
  expect(drawn()).toEqual({ ...whole, muscles: [3, 4, 5] }); // its own part, the head, stays whole
  without("plain", [4]);
  expect(drawn()).toEqual({ ...whole, muscles: [], bones: [] });
  without("face", [4]);
  expect(drawn()).toEqual({ ...whole, muscles: [0, 1, 2, 6, 7, 8], bones: [] });
  without("face");
  expect(drawn()).toEqual(whole);
});

it("takes the layers of files beside its own in one order, whichever of them is there first", () => {
  const layers = [
    { id: "bones", index: 1 },
    { id: "skin", index: 3, cover: true },
    { id: "fat", index: 2, cover: true },
    { id: "muscles", index: 0 },
  ];
  const plainHead = { files: { glb: "a.head.glb" }, layers: [{ id: "head", index: 0 }], replaces: [] };
  const whole = { ...meta, layers, files: {}, plainHead } as unknown as Meta;
  const parted = { ...whole, files: { coverMeshopt: "a.cover.glb" } } as Meta;
  expect(besides(whole).map((b) => b.part)).toEqual(["head"]); // the cover is in the figure's own file
  const [cover, head] = besides(parted);
  expect(cover).toEqual({ part: "cover", file: "a.cover.glb", layers: [{ id: "fat", index: 0 }, { id: "skin", index: 1 }] }); // prettier-ignore
  const skinned = () => {
    const mesh = new THREE.SkinnedMesh(layer("", [3])[1].mesh.geometry);
    mesh.geometry.computeBoundingSphere();
    mesh.bind(new THREE.Skeleton([Object.assign(new THREE.Bone(), { name: "pelvis" })]));
    return mesh;
  };
  const added = (...files: (typeof cover)[]) => {
    const own = skinned();
    new THREE.Group().add(own);
    const model = {
      layers: { muscles: { mesh: own, prepassMesh: {}, veilMesh: {} } },
      boneByName: new Map([["pelvis", own.skeleton.bones[0]]]),
    } as unknown as Model;
    const texture = new THREE.Texture();
    for (const file of files) addBeside(model, parted, file, file.layers.map(skinned), texture, texture);
    return Object.values(model.layers).map(({ id, cover, visible }) => [id, cover, visible]);
  };
  const joined = [["fat", true, false], ["skin", true, false], ["head", true, false]]; // prettier-ignore
  expect(added(cover, head).slice(1)).toEqual(joined);
  expect(added(head, cover).slice(1)).toEqual(joined);
});

it("finds what lies deep by the shade baked into it", () => {
  const model = { layers: Object.fromEntries([layer("muscles", [3, 4], 0.1), layer("bones", [4], 0.9)]) };
  expect([...deepCells(model as unknown as Model, meta)]).toEqual([3]); // the other is dark on one side alone
});
