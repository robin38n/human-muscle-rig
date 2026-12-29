import * as THREE from "three";
import type { Anchor, BandProp, PropSpec } from "./meta";
import type { JointWorld } from "./rings";

export interface BandParts {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
  taut: boolean;
  end: THREE.Vector3;
  length: number;
  radius: number;
}

const Y = new THREE.Vector3(0, 1, 0);

export function stretched(band: BandProp, end: THREE.Vector3): BandParts {
  const d = end.clone().sub(new THREE.Vector3(...band.at));
  const length = d.length();
  const thin = Math.sqrt(band.length / Math.max(length, 1e-9));
  return {
    position: d.clone().multiplyScalar(0.5),
    quaternion: new THREE.Quaternion().setFromUnitVectors(Y, d.clone().divideScalar(Math.max(length, 1e-9))),
    scale: new THREE.Vector3(thin, length, thin),
    taut: band.length <= length && length <= band.longest,
    end,
    length,
    radius: band.radius * thin,
  };
}

export function bandsOf(props: PropSpec[], anchors: Record<string, Anchor>, world: JointWorld): Map<string, BandParts> {
  const out = new Map<string, BandParts>();
  for (const prop of props) {
    if (prop.kind !== "band") continue;
    const anchor = anchors[prop.anchor];
    if (!anchor?.joint) continue;
    out.set(prop.id, stretched(prop, new THREE.Vector3(...anchor.offset!).applyMatrix4(world(anchor.joint))));
  }
  return out;
}

export function placeBands(group: THREE.Object3D, bands: Map<string, BandParts>): void {
  for (const [id, parts] of bands) {
    const strand = group.getObjectByName(id)?.children.find((child) => child.name === "band");
    if (!strand) continue;
    strand.visible = parts.taut;
    strand.position.copy(parts.position);
    strand.quaternion.copy(parts.quaternion);
    strand.scale.copy(parts.scale);
  }
}
