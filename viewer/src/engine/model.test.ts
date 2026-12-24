import * as THREE from "three";
import { expect, it } from "vitest";
import { litAsItsFront } from "./model";

it("lights a face met from behind by its normal as it is", () => {
  const shader = { fragmentShader: THREE.ShaderLib.standard.fragmentShader };
  const turned = "normal *= faceDirection;";
  expect(THREE.ShaderChunk.normal_fragment_begin).toContain(turned); // else three.js says it in other words now
  litAsItsFront(shader);
  expect(shader.fragmentShader).toContain("vec3 normal = normalize( vNormal );");
  expect(shader.fragmentShader).not.toContain(turned);
  expect(shader.fragmentShader).not.toContain("#include <normal_fragment_begin>");
});
