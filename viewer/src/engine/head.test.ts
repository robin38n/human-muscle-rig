import * as THREE from "three";
import { expect, it } from "vitest";
import type { Head, Meta } from "./meta";
import { type Model, addBeside, deepCells, leaveOut } from "./model";

const CELLS = 16;
const meta = {
  palette: { cells: CELLS },
  structures: [
    { id: "head", cell: 2 },
    { id: "eye", cell: 3, part: "face_shell" },
    { id: "neck", cell: 4 },
  ],
  face: { files: {}, layers: [], replaces: ["head"] },
} as unknown as Meta;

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
      Object.values(model.layers).map(({ id, mesh: { geometry } }) => {
        const faces = [...(geometry.index!.array as Uint16Array)];
        return [id, faces.slice(0, geometry.drawRange.count)];
      }),
    );
  const whole = drawn();
  const lists = new Set<THREE.BufferAttribute>();
  const without = (head: Head, hidden: number[] = []) => {
    leaveOut(model as unknown as Model, meta, head, new Set(hidden));
    lists.add(model.layers.muscles.mesh.geometry.index!);
  };
  without("plain");
  expect(drawn()).toEqual({ ...whole, muscles: [3, 4, 5] });
  without("plain", [4]);
  expect(drawn()).toEqual({ ...whole, muscles: [], bones: [] });
  without("face", [4]);
  expect(drawn()).toEqual({ muscles: [0, 1, 2, 6, 7, 8], bones: [], shell: [] });
  without("face");
  expect(drawn()).toEqual({ ...whole, shell: [] });
  for (const hidden of [[3], [], [4], []]) without("face", hidden);
  expect(drawn()).toEqual({ ...whole, shell: [] });
  expect(lists.size).toBe(2);
});

it("takes the parts of the face on its own bones, hidden until they are asked for", () => {
  const skinned = () => {
    const mesh = new THREE.SkinnedMesh(layer("", [3])[1].mesh.geometry);
    mesh.geometry.computeBoundingSphere();
    mesh.bind(new THREE.Skeleton([Object.assign(new THREE.Bone(), { name: "pelvis" })]));
    return mesh;
  };
  const own = skinned();
  new THREE.Group().add(own);
  const [pelvis] = own.skeleton.bones;
  const model = {
    layers: { muscles: { mesh: own, prepassMesh: {}, veilMesh: {} } },
    boneByName: new Map([["pelvis", pelvis]]),
  } as unknown as Model;
  const face = { file: "a.face.glb", layers: [{ id: "face_muscles", index: 0, with: "muscles" }] };
  const packed = skinned();
  packed.skeleton.boneInverses[0].makeScale(2, 2, 2);
  packed.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(1, 2, 3), 4);
  addBeside(model, meta, face, [packed], new THREE.Texture(), new THREE.Texture());
  const { id, of, beside, visible, mesh } = model.layers.face_muscles;
  expect([id, of, beside, visible]).toEqual(["face_muscles", "muscles", true, false]);
  expect(mesh.skeleton.bones[0]).toBe(pelvis);
  expect(mesh.skeleton.boneInverses[0].elements[0]).toBe(2);
  expect(mesh.boundingSphere).toEqual(new THREE.Sphere(new THREE.Vector3(2, 4, 6), 8));
});

it("tells each vertex its structure, a patch that of what covers it and the bones none", () => {
  const own = new THREE.SkinnedMesh(layer("", [1, 2, 5, 9])[1].mesh.geometry);
  own.geometry.computeBoundingSphere();
  own.bind(new THREE.Skeleton([Object.assign(new THREE.Bone(), { name: "pelvis" })]));
  new THREE.Group().add(own);
  const model = {
    layers: { muscles: { mesh: own, prepassMesh: {}, veilMesh: {} } },
    boneByName: new Map([["pelvis", own.skeleton.bones[0]]]),
  };
  const structures = [
    { id: "hip", cell: 1, layer: "bones" },
    { id: "psoas", cell: 2, layer: "muscles" },
    { id: "sartorius", cell: 5, layer: "muscles" },
  ];
  const known = { ...meta, structures, patches: [{ cell: 9, covering: "sartorius", deep: ["psoas"] }] };
  const parts = { file: "", layers: [{ id: "more", index: 0 }] };
  addBeside(
    model as unknown as Model,
    known as unknown as Meta,
    parts,
    [own],
    new THREE.Texture(),
    new THREE.Texture(),
  );
  const { array } = own.geometry.attributes.structure;
  const names = [0, 1, 2, 3].map((face) => array[6 * face] + (array[6 * face + 1] << 8));
  expect(names).toEqual([0, 3, 6, 6]);
});

it("finds what lies deep by the shade baked into it", () => {
  const model = { layers: Object.fromEntries([layer("muscles", [3, 4], 0.1), layer("bones", [4], 0.9)]) };
  expect([...deepCells(model as unknown as Model, meta)]).toEqual([3]);
});
