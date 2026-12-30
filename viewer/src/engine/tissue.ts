import * as THREE from "three";
import type { StretchedTissue, Vec3 } from "./meta";

export function twist(q: THREE.Quaternion, [x, y, z]: Vec3): number {
  const angle = 2 * Math.atan2(q.x * x + q.y * y + q.z * z, q.w);
  return THREE.MathUtils.radToDeg(THREE.MathUtils.euclideanModulo(angle + Math.PI, 2 * Math.PI) - Math.PI);
}

export function tension({ most, rest, pulls }: StretchedTissue, angle: (rotation: string) => number): number {
  const torque = pulls.reduce((sum, { torque, by }) => {
    const turned = Object.entries(by).reduce((all, [rotation, perDegree]) => all + perDegree * angle(rotation), 0);
    return sum + torque * Math.exp(turned);
  }, rest);
  return THREE.MathUtils.clamp(torque, -most, most);
}
