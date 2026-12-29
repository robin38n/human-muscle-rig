import * as THREE from "three";
import { expect, it, vi } from "vitest";
import type { Meta } from "./meta";
import { type Model, litAsItsFront, loadModel, restPosition, sample, setPose } from "./model";

it("lights a face met from behind by its normal as it is", () => {
  const shader = { fragmentShader: THREE.ShaderLib.standard.fragmentShader };
  const turned = "normal *= faceDirection;";
  expect(THREE.ShaderChunk.normal_fragment_begin).toContain(turned);
  litAsItsFront(shader);
  expect(shader.fragmentShader).toContain("vec3 normal = normalize( vNormal );");
  expect(shader.fragmentShader).not.toContain(turned);
  expect(shader.fragmentShader).not.toContain("#include <normal_fragment_begin>");
});

it("tells the share of the length a GLB gives in its header, not of a packed one on its way", async () => {
  const glb = new Uint8Array(100);
  new DataView(glb.buffer).setUint32(8, 200, true);
  const asked = Promise.resolve(new Response(glb, { headers: { "Content-Length": "100" } }));
  const progress = vi.fn();
  await expect(loadModel("a.glb", {} as Meta, null!, null!, "full", progress, asked)).rejects.toThrow();
  expect(progress.mock.calls).toEqual([[0.5]]);
});

it("samples a skinned mesh, whose programs the layers share", () => {
  expect(sample(new THREE.MeshBasicMaterial())).toBeInstanceOf(THREE.SkinnedMesh);
});

const restOf = (bone: THREE.Bone) => ({
  p: bone.position.clone(),
  q: bone.quaternion.clone(),
  s: bone.scale.clone(),
});

it("shows the last frame of a clip at its end", () => {
  const bone = Object.assign(new THREE.Bone(), { name: "pelvis" });
  const scene = new THREE.Group().add(bone);
  const track = new THREE.VectorKeyframeTrack("pelvis.position", [0, 2], [0, 0, 0, 0, 1, 0]);
  const clips = new Map([["lift", new THREE.AnimationClip("lift", -1, [track])]]);
  const mixer = new THREE.AnimationMixer(scene);
  setPose({ scene, bones: [bone], rest: [restOf(bone)], layers: {}, mixer, clips } as unknown as Model, "lift", 2);
  expect(bone.position.y).toBe(1);
});

it("places a vertex through the skeleton, where a compressed file keeps its scale", () => {
  const bone = new THREE.Bone();
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([1, 0, 0], 3));
  geometry.setAttribute("skinIndex", new THREE.Uint16BufferAttribute([0, 0, 0, 0], 4));
  geometry.setAttribute("skinWeight", new THREE.Float32BufferAttribute([1, 0, 0, 0], 4));
  const mesh = new THREE.SkinnedMesh(geometry);
  const scene = new THREE.Group().add(bone, mesh);
  mesh.bind(new THREE.Skeleton([bone], [new THREE.Matrix4().makeScale(2, 2, 2)]), new THREE.Matrix4());
  const model = { scene, bones: [bone], rest: [restOf(bone)], layers: { muscles: { mesh } } } as unknown as Model;
  expect(restPosition(model, "muscles", 0)).toEqual([2, 0, 0]);
});
