import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { meta } from "../state/harness";
import { bandsOf } from "./bands";
import type { Hold, Pose, PropSpec, Vec3 } from "./meta";
import { Mirror } from "./mirror";
import { Rig, fromRotations } from "./rig";
import { ringsOf } from "./rings";
import { Stretch } from "./stretch";

// On the examples of the built model, as an app mirrors them (docs/INTEGRATION.md, "The other side").
describe.skipIf(!meta)("the mirror image of a pose", () => {
  if (!meta) return;
  const m = meta;
  const mirror = new Mirror(m);
  const rig = new Rig(m);
  // each moved aside, which no example is
  const poses = Object.entries(m.poses).map(
    ([
      name,
      {
        rootTranslation: [x, y, z],
        ...pose
      },
    ]) => {
      return [name, { ...pose, rootTranslation: [x + 0.3, y, z] } as Pose] as const;
    },
  );
  const twin = new Map(m.joints.map((j) => [j.name, j.mirror]));
  const world = ({ rotations, rootTranslation }: Pose) => {
    const { position, rotation } = rig.world(fromRotations(rig, rotations), rootTranslation);
    return (joint: string) => {
      const i = rig.index.get(joint)!;
      return new THREE.Matrix4().makeRotationFromQuaternion(rotation[i]).setPosition(position[i]);
    };
  };
  const across = (p: THREE.Vector3) => new THREE.Vector3(-p.x, p.y, p.z);
  const otherAnchor = (name: string) => name.replace(/_[rl]$/, (side) => (side === "_r" ? "_l" : "_r"));

  it("has the pose itself as its mirror image", () => {
    for (const [name, pose] of poses) {
      const { rotations, rootTranslation } = pose;
      expect(mirror.pose(mirror.pose(pose)), name).toEqual({ rotations, rootTranslation });
    }
  });

  it("puts each joint, and each place that is held, across from where its twin was", () => {
    let held = 0;
    for (const [name, pose] of poses) {
      const [was, is] = [world(pose), world(mirror.pose(pose))];
      const at = (w: typeof was, joint: string, offset = [0, 0, 0]) =>
        new THREE.Vector3(...offset).applyMatrix4(w(joint));
      for (const joint of twin.keys()) {
        expect(at(is, twin.get(joint)!).distanceTo(across(at(was, joint))), `${name} ${joint}`).toBeLessThan(1e-9);
      }
      for (const [anchor, { joint, offset }] of Object.entries(m.anchors)) {
        if (!joint || !pose.hold?.[anchor]) continue;
        const other = m.anchors[otherAnchor(anchor)];
        const place = at(is, other.joint!, other.offset);
        expect(place.distanceTo(across(at(was, joint, offset))), `${name} ${anchor}`).toBeLessThan(1e-6);
        held++;
      }
    }
    expect(held).toBeGreaterThan(20);
  });

  it("stretches each muscle as its twin was", () => {
    const stretch = new Stretch(m, rig);
    const paired = m.structures.filter((s) => s.mirror && s.attachments);
    for (const [name, pose] of poses) {
      const was = stretch.ratios(fromRotations(rig, pose.rotations));
      const is = stretch.ratios(fromRotations(rig, mirror.pose(pose).rotations));
      for (const { id, mirror } of paired) expect(is.get(mirror!), `${name} ${id}`).toBeCloseTo(was.get(id)!, 9);
    }
  });

  it("uses the twins of the muscles in use, as hard, and one of the midline itself", () => {
    const use = { drives: { biceps_brachii_long_r: 0.8, skull: 0.1 }, holds: { gluteus_medius_l: 0.3 } };
    const twins = { drives: { biceps_brachii_long_l: 0.8, skull: 0.1 }, holds: { gluteus_medius_r: 0.3 } };
    expect(mirror.use(use)).toEqual(twins);
    for (const [, { use }] of poses) if (use) expect(mirror.use(mirror.use(use))).toEqual(use);
  });

  it("has its rings and its band, of the equipment mirrored, as the pose has them, seen in the mirror", () => {
    const seen = ([x, y, z]: Vec3): Vec3 => [-x, y, z];
    const banded: PropSpec = {
      id: "band",
      kind: "band",
      at: [-0.08, 2.29, 0.01],
      anchor: "instep_r",
      length: 1,
      longest: 2.5,
      radius: 0.006,
    };
    for (const [name, more] of [
      ["ring_support", []],
      ["chin_up_hang", [banded]],
    ] as const) {
      const pose = m.poses[name];
      const props = [...m.setups[pose.setup!].props!, ...more];
      const turned = props.map((p) => ({
        ...p,
        at: seen(p.at),
        ...(p.kind === "band" && { anchor: otherAnchor(p.anchor) }),
      }));
      const hold = Object.fromEntries(
        Object.entries(pose.hold!).map(([anchor, on]) => [
          otherAnchor(anchor),
          "point" in on ? { ...on, point: seen(on.point) } : on,
        ]),
      );
      const drawn = (props: PropSpec[], hold: Hold, pose: Pose) => [
        ...[...ringsOf(props, hold, m.anchors, world(pose)).values()].flatMap(({ ring, strap }) => [
          ring,
          { position: new THREE.Vector3(), quaternion: strap.quaternion },
        ]),
        ...bandsOf(props, m.anchors, world(pose)).values(),
      ];
      const was = drawn(props, pose.hold!, pose);
      expect(was.length, name).toBeGreaterThan(0);
      drawn(turned, hold, mirror.pose(pose)).forEach(({ position, quaternion }, i) => {
        const { x, y, z, w } = was[i].quaternion;
        expect(position.distanceTo(across(was[i].position)), name).toBeLessThan(1e-9);
        expect(quaternion.angleTo(new THREE.Quaternion(x, -y, -z, w)), name).toBeLessThan(1e-6);
      });
    }
  });

  it("finds where the joints of the pose are from its mirror image", () => {
    for (const name of ["human_flag", "deep_lunge"]) {
      const [was, back] = [world(m.poses[name]), mirror.world(world(mirror.pose(m.poses[name])))];
      for (const joint of twin.keys()) {
        back(joint).elements.forEach((e, i) => expect(e, `${name} ${joint}`).toBeCloseTo(was(joint).elements[i], 9));
      }
    }
  });
});
