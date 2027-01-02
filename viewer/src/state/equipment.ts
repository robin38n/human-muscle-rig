import * as THREE from "three";
import { type Anchor, type Holds, type Target, halfOf, toTarget } from "../engine/holds";
import type { PropSpec } from "../engine/meta";
import type { Rig } from "../engine/rig";
import { ringGrip } from "../engine/rings";

export function choicesOn(props: PropSpec[], { point, hand }: { point: boolean; hand: boolean }): string[] {
  const held = props.filter((p) => (p.kind === "ring" ? hand : p.kind !== "band" && (point || p.kind === "box")));
  return ["floor", ...(point ? ["pin"] : []), ...held.map((p) => p.id)];
}

export function targetOn(
  on: string,
  anchor: Anchor,
  props: PropSpec[],
  placer: Holds,
  world: ReturnType<Rig["world"]>,
): Target {
  if (on === "floor") return toTarget("plane", new THREE.Vector3(), new THREE.Vector3(0, 1, 0), "floor");
  if (on === "pin") return toTarget("point", placer.at(anchor, world));
  const prop = props.find((p) => p.id === on)!;
  const at = new THREE.Vector3(...prop.at);
  if (prop.kind === "ring")
    return { ...toTarget("point", new THREE.Vector3(...ringGrip(prop)), null, prop.id), tilt: 0 };
  if (prop.kind === "band") throw new Error(`${prop.id} is a band: it holds nothing`);
  if (prop.kind === "cylinder") {
    const axis = new THREE.Vector3().setComponent("xyz".indexOf(prop.axis), 1);
    return toTarget("line", at, axis, prop.id);
  }
  const joints = anchor.joint !== null ? [] : anchor.region.map((j) => world.position[j]);
  const near =
    anchor.joint !== null
      ? placer.at(anchor, world)
      : joints.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(joints.length);
  const away = near
    .sub(at)
    .toArray()
    .map((d, i) => d / prop.size[i]);
  const i = away.map(Math.abs).indexOf(Math.max(...away.map(Math.abs)));
  const normal = new THREE.Vector3().setComponent(i, Math.sign(away[i]) || 1);
  return {
    ...toTarget("plane", at.addScaledVector(normal, prop.size[i] / 2), normal, prop.id),
    half: halfOf(prop.size),
  };
}
