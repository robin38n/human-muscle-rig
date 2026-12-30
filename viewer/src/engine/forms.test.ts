import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { Forms, sharesOf } from "./forms";
import type { Layer, Shape } from "./meta";

const about = (degrees: number) => [0, 0, Math.sin((degrees * Math.PI) / 360), Math.cos((degrees * Math.PI) / 360)];

const shape: Shape = {
  id: "arm_r",
  names: ["arm_r_1"],
  joints: ["lower_r"],
  width: [0.5],
  scale: [[1]],
  poses: [[about(0)], [about(180)]] as Shape["poses"],
  offset: [0.25],
  factors: [[-1], [0.5]],
};

function part(scale = 1) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 1, 0], 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
  geometry.morphAttributes.position = [new THREE.Float32BufferAttribute([0, 0, 0, 0, 0, 2, 0, 0, 0], 3)];
  geometry.morphAttributes.normal = [new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0, 0, 0, 0], 3)];
  const mesh = new THREE.Mesh(geometry);
  mesh.userData.shapeScale = scale;
  const bone = Object.assign(new THREE.Bone(), { name: "lower_r" });
  const layers = [{ id: "arm_r_muscles", shapes: ["arm_r_1"] }] as Layer[];
  const forms = new Forms([shape], layers, new Map([["arm_r_muscles", mesh]]), new Map([["lower_r", bone]]));
  return { mesh, bone, forms, at: () => [...mesh.geometry.attributes.position.array] };
}

describe("shapes", () => {
  it("normalizes the direction left after a shape cancels the rest normal", () => {
    const driver = { ...shape, offset: [1], factors: [[0], [0]] };
    const layers = [{ id: "muscles", shapes: driver.names }] as Layer[];
    const geometry = new THREE.BufferGeometry();
    const point = (...xyz: number[]) => new THREE.Float32BufferAttribute(xyz, 3);
    geometry.setAttribute("position", point(0, 0, 0, 1, 0, 0));
    geometry.setAttribute("normal", point(0, 0, 1, 0, 0, 1));
    geometry.morphAttributes.position = [point(0, 0, 0, 0, 0, 0)];
    geometry.morphAttributes.normal = [point(0, 0, -1, 3e-30, -4e-30, -1)];
    const meshes = new Map([["muscles", new THREE.Mesh(geometry)]]);
    const forms = new Forms([driver], layers, meshes, new Map([["lower_r", new THREE.Bone()]]));
    expect(forms.update()).toBe(true);
    expect(geometry.attributes.normal.array).toEqual(Float32Array.of(0, 0, 0, 0.6, -0.8, 0));
  });

  it("uses the layer's order for active shapes on either side of an unused one", () => {
    const names = ["arm_r_1", "arm_r_2", "arm_r_3"];
    const driver = {
      ...shape,
      names,
      offset: [0.25, 0, -0.5],
      factors: [
        [0, 0, 0],
        [0, 0, 0],
      ],
    };
    const layers = [{ id: "arm_r_muscles", shapes: names.slice().reverse() }] as Layer[];
    const geometry = new THREE.BufferGeometry();
    const point = (...xyz: number[]) => new THREE.Float32BufferAttribute(xyz, 3);
    geometry.setAttribute("position", point(0, 0, 0, 9, 8, 7));
    geometry.setAttribute("normal", point(0, 0, 1, 1, 0, 0));
    geometry.morphAttributes.position = [point(1, 2, 4, 0, 0, 0), point(1, 1, 1, 1, 1, 1), point(1, -2, 8, 4, 8, -4)];
    geometry.morphAttributes.normal = [point(1, 0, 0, 0, 0, 0), point(1, 1, 1, 1, 1, 1), point(0, 2, 0, 0, 0, 4)];
    const meshes = new Map([["arm_r_muscles", new THREE.Mesh(geometry)]]);
    const forms = new Forms([driver], layers, meshes, new Map([["lower_r", new THREE.Bone()]]));
    expect(forms.update()).toBe(true);
    expect([...geometry.attributes.position.array]).toEqual([-0.25, -1.5, 0, 10, 10, 6]);
    const n = Math.hypot(-0.5, 0.5, 1);
    expect(geometry.attributes.normal.array).toEqual(
      Float32Array.of(-0.5 / n, 0.5 / n, 1 / n, Math.SQRT1_2, 0, Math.SQRT1_2),
    );
  });

  it("uses the share of the compressed mesh for its positions and normals", () => {
    const { mesh, bone, forms, at } = part(8);
    bone.quaternion.fromArray(about(180));
    forms.update();
    const share = 8 * sharesOf(shape, [about(180)])[0];
    expect(at()[5]).toBeCloseTo(2 * share, 6);
    const n = new THREE.Vector3().fromBufferAttribute(mesh.geometry.attributes.normal as THREE.BufferAttribute, 1);
    expect(n.x / n.z).toBeCloseTo(share, 5);
  });

  it("are taken by the turns of their joints, alike for q and -q", () => {
    const wanted = (a: number) => {
      const [near, far] = [Math.sin((a * Math.PI) / 360) ** 2, Math.cos((a * Math.PI) / 360) ** 2];
      return 0.25 - Math.sqrt(0.25 + near) + 0.5 * Math.sqrt(0.25 + far);
    };
    for (const a of [0, 40, 180, 300]) {
      expect(sharesOf(shape, [about(a)])[0]).toBeCloseTo(wanted(a), 12);
      expect(sharesOf(shape, [about(a).map((v) => -v)])[0]).toBeCloseTo(wanted(a), 12);
    }
  });

  it("measure how far a pose is by each joint alone and by both", () => {
    const two: Shape = {
      ...shape,
      joints: ["upper_r", "lower_r"],
      width: [0.4, 0.1, 0.2],
      scale: [
        [1, 0],
        [0, 0.5],
        [0.25, 0.25],
      ],
      poses: [[about(0), about(0)]] as Shape["poses"],
      factors: [[2]],
    };
    const far = (a: number) => Math.sin((a * Math.PI) / 360) ** 2;
    const [a, b] = [far(100), far(40)];
    const wanted = Math.sqrt(0.16 + a) + Math.sqrt(0.01 + 0.5 * b) + Math.sqrt(0.04 + 0.25 * (a + b));
    expect(sharesOf(two, [about(100), about(40)])[0]).toBeCloseTo(0.25 + 2 * wanted, 12);
  });

  it("move their vertices with the bones as they stand, and only those", () => {
    const { mesh, bone, forms, at } = part();
    bone.quaternion.fromArray(about(180));
    expect(forms.update()).toBe(true);
    const share = sharesOf(shape, [about(180)])[0];
    expect(at()[5]).toBeCloseTo(2 * share, 6);
    expect(at().filter((_, i) => i !== 5)).toEqual([0, 0, 0, 1, 0, 0, 1, 0]);
    const n = new THREE.Vector3().fromBufferAttribute(mesh.geometry.attributes.normal as THREE.BufferAttribute, 1);
    expect(n.length()).toBeCloseTo(1, 6);
    expect(n.x / n.z).toBeCloseTo(share, 5);
    expect(forms.update()).toBe(false);
  });

  it("are put back for what is worked out without them, and leave the graphics card no targets", () => {
    const { mesh, bone, forms, at } = part();
    bone.quaternion.fromArray(about(90));
    forms.update();
    forms.still();
    expect(at()).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
    expect(forms.update()).toBe(true);
    expect(mesh.geometry.morphAttributes).toEqual({});
    expect(mesh.morphTargetInfluences).toBeUndefined();
  });
});
