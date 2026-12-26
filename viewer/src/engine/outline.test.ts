import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { meta } from "../state/harness";
import type { Meta } from "./meta";
import type { Model } from "./model";
import { Extent, Outline } from "./outline";
import { Rig, fromRotations } from "./rig";

// Two blocks on two joints, the upper one 1 m over the lower, as a skinned mesh whose bones have a scale of their own in,
// as a compressed model's do.
function blocks(cover = false) {
  const bones = [new THREE.Bone(), new THREE.Bone()];
  bones.forEach((b, i) => (b.name = ["low", "high"][i]));
  bones[1].position.y = 1;
  bones[0].add(bones[1]);
  const low = new THREE.BoxGeometry(0.4, 0.2, 0.2);
  const high = new THREE.BoxGeometry(0.2, 0.6, 0.2).translate(0, 1.3, 0);
  const at = [...low.attributes.position.array, ...high.attributes.position.array].map((v) => v / 2);
  const count = at.length / 3;
  const geometry = new THREE.BufferGeometry()
    .setAttribute("position", new THREE.Float32BufferAttribute(at, 3))
    .setAttribute("skinIndex", new THREE.Uint16BufferAttribute(Array.from({ length: count }, () => [0, 1, 0, 0]).flat(), 4))
    .setAttribute("skinWeight", new THREE.Float32BufferAttribute(Array.from({ length: count }, (_, i) => (i < count / 2 ? [0.9, 0.1, 0, 0] : [0.2, 0.8, 0, 0])).flat(), 4)); // prettier-ignore
  const scene = new THREE.Group().add(bones[0]);
  scene.updateMatrixWorld(true);
  const twice = new THREE.Matrix4().makeScale(2, 2, 2);
  const mesh = new THREE.SkinnedMesh(geometry);
  mesh.bind(new THREE.Skeleton(bones, bones.map((b) => b.matrixWorld.clone().invert().multiply(twice))), new THREE.Matrix4()); // prettier-ignore
  return { scene, layers: { body: { mesh, cover } } } as unknown as Model;
}
const joint = (name: string, parent: string | null, y: number) => ({ name, parent, mirror: name, position: [0, y, 0], dof: { flexion: [1, 0, 0] } }); // prettier-ignore
const TWO = { joints: [joint("low", null, 0), joint("high", "low", 1)], anchors: {} } as unknown as Meta;

describe("the outline of a figure", () => {
  const rig = new Rig(TWO);
  const stood = rig.world(fromRotations(rig, {}));
  const outline = Outline.of(blocks(), TWO);

  it("is the corners of its skin, by the joint that carries most of each", () => {
    const { min, max } = new THREE.Box3().setFromPoints(outline.points(stood));
    expect(min.toArray()).toEqual([-0.2, -0.1, -0.1].map((v) => expect.closeTo(v, 6)));
    expect(max.toArray()).toEqual([0.2, 1.6, 0.1].map((v) => expect.closeTo(v, 6)));
    expect(outline.points(stood)).toHaveLength(16); // each corner once
    expect(outline.lowest(stood)).toBeCloseTo(-0.1);
  });

  it("goes with the joints", () => {
    const bent = rig.world(rig.solve({ low: { flexion: 90 } }), [0, 0.5, 0]); // over forwards
    const { max } = new THREE.Box3().setFromPoints(outline.points(bent));
    expect(max.z).toBeCloseTo(1.6);
    expect(outline.lowest(bent)).toBeCloseTo(Math.min(...outline.points(bent).map((p) => p.y)));
  });

  it("tells how thick a limb is, and where the middle of a joint's flesh lies", () => {
    expect(outline.middle(1)!.toArray()).toEqual([0, 0.3, 0].map((v) => expect.closeTo(v, 6)));
    expect(outline.thickness(1, new THREE.Vector3(0, 0.6, 0))).toBeCloseTo(Math.hypot(0.1, 0.1));
  });

  it("leaves the cover out, and has some flesh round every joint where there is no skin to measure", () => {
    expect(Outline.of(blocks(true), TWO).points(stood)).toEqual([]);
    const { min, max } = new THREE.Box3().setFromPoints(Outline.bare(TWO).points(stood));
    expect([min.x, max.y]).toEqual([expect.closeTo(-0.06), expect.closeTo(1.06)]);
  });

  it.skipIf(!meta)("reaches as far as the places on the skin that the metadata names", () => {
    const whole = new Rig(meta!);
    const { max, min } = new THREE.Box3().setFromPoints(
      Outline.bare(meta!).points(whole.world(fromRotations(whole, {}))),
    );
    const height = (name: string) => meta!.joints.find((j) => j.name === name)!.position[1];
    const { joint, offset } = meta!.anchors.crown;
    expect([min.y, max.y]).toEqual(
      [height("toes_r") - 0.06, height(joint!) + offset![1]].map((y) => expect.closeTo(y, 6)),
    );
  });
});

describe("the room that points take", () => {
  it("is told by those that lie farthest out", () => {
    const ball = Array.from({ length: 500 }, (_, i) => new THREE.Vector3().setFromSphericalCoords(1 - (i % 2) / 2, Math.acos(1 - (2 * i) / 499), i * 2.4)); // prettier-ignore
    const { points } = new Extent().add(ball.slice(0, 200)).add(ball.slice(200));
    expect(points.length).toBeLessThan(85);
    const [all, some] = [ball, points].map((p) => new THREE.Box3().setFromPoints(p).getSize(new THREE.Vector3()));
    expect(all.distanceTo(some)).toBeLessThan(0.05);
  });
});
