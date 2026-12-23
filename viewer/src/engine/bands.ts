// A band between a prop and the body (docs/INTEGRATION.md, "Equipment"; pipeline/props.py `Prop.stretched`): a round
// strand drawn taut from its `at` to its anchor's point each frame, thinner as it stretches, hidden where it is slack
// or stretched past its longest. It holds nothing: the figure is placed without it.
import * as THREE from "three";
import type { Anchor, BandProp, PropSpec } from "./meta";
import type { JointWorld } from "./rings";

/** The node `band` under a band's node (at the prop's `at`): a cylinder along y of height 1 and the band's radius. */
export interface BandParts {
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  scale: THREE.Vector3;
  /** Drawn: neither slack nor stretched past its longest. */
  taut: boolean;
  /** Its free end (world), its length and its radius as drawn. */
  end: THREE.Vector3;
  length: number;
  radius: number;
}

const Y = new THREE.Vector3(0, 1, 0);

/** A band from its `at` to `end` (world): its radius `radius · √(length / its length now)`, as rubber keeps its volume. */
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

/** Every band of `props` to the point of its anchor, the joints' world matrices given by `world`. */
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

/** Sets the node `band` under each band's node of a setup's group where `bands` puts it, hidden where not taut. */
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
