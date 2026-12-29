import * as THREE from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { type Theme, raw } from "./backdrop";
import type { Meta } from "./meta";
import type { Rig } from "./rig";

export const CENTRES = ["off", "on"] as const;
export type Centre = (typeof CENTRES)[number];

export const GUIDE_LAYER = 2;

export interface Segment {
  joint: number;
  share: number;
  offset: THREE.Vector3;
}

export function segmentsOf(meta: Meta, rig: Rig): Segment[] {
  return (meta.masses ?? []).map((m) => ({
    joint: rig.index.get(m.joint)!,
    share: m.share,
    offset: new THREE.Vector3(...m.offset),
  }));
}

const _at = new THREE.Vector3();

export function centreOfMass(segments: Segment[], world: ReturnType<Rig["world"]>, out = new THREE.Vector3()) {
  out.set(0, 0, 0);
  let total = 0;
  for (const { joint, share, offset } of segments) {
    out.addScaledVector(_at.copy(offset).applyQuaternion(world.rotation[joint]).add(world.position[joint]), share);
    total += share;
  }
  return total ? out.divideScalar(total) : out;
}

export const INK: Record<Theme, number> = { light: 0x1c2126, dark: 0xe6e8eb };
export const PAPER: Record<Theme, number> = { light: 0xffffff, dark: 0x121416 };

const LINE = 1.5;
const HALO = 4.5;
const MARK = 16;
const FOOT = 7;
const TOP = 0.25;

const DOT_VERTEX = `
  uniform float size;
  uniform float pixels;
  void main() {
    gl_PointSize = size * pixels;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const DOT_FRAGMENT = `
  uniform vec3 ink;
  uniform vec3 paper;
  uniform float quartered;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    float edge = fwidth(r);
    float disc = 1.0 - smoothstep(1.0 - edge, 1.0, r);
    if (disc <= 0.0) discard;
    vec3 quarters = mix(paper, ink, step(0.0, p.x * p.y));
    quarters = mix(mix(paper, ink, 0.5), quarters, smoothstep(0.0, edge, min(abs(p.x), abs(p.y))));
    vec3 color = mix(ink, quarters, quartered);
    color = mix(color, ink, smoothstep(0.62 - edge, 0.62, r));
    color = mix(color, paper, smoothstep(0.8 - edge, 0.8, r));
    gl_FragColor = vec4(color, disc);
  }
`;

export interface Guide {
  group: THREE.Group;
  place(centre: THREE.Vector3, top: number): void;
  setTheme(theme: Theme): void;
  dispose(): void;
}

export function guideTop(world: ReturnType<Rig["world"]>): number {
  let top = 0;
  for (const p of world.position) top = Math.max(top, p.y);
  return top + TOP;
}

export function createGuide(): Guide {
  const group = new THREE.Group();
  const shared = { ink: { value: raw(0) }, paper: { value: raw(0) }, pixels: { value: 1 } };
  const dot = (size: number, quartered: number) => {
    const material = new THREE.ShaderMaterial({
      uniforms: { ...shared, size: { value: size }, quartered: { value: quartered } },
      vertexShader: DOT_VERTEX,
      fragmentShader: DOT_FRAGMENT,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    });
    const point = new THREE.Points(
      new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(3, 3)),
      material,
    );
    point.onBeforeRender = (renderer) => (shared.pixels.value = renderer.getPixelRatio());
    return point;
  };

  const geometry = new LineGeometry().setPositions([0, 0, 0, 0, 1, 0]);
  const stroke = (width: number, opacity: number) => {
    const material = new LineMaterial({
      linewidth: width,
      worldUnits: false,
      transparent: true,
      opacity,
      depthTest: false,
      depthWrite: false,
    });
    return new Line2(geometry, material);
  };
  const [halo, line, mark, foot] = [stroke(HALO, 0.6), stroke(LINE, 0.9), dot(MARK, 1), dot(FOOT, 0)];
  const parts = [halo, line, foot, mark];
  parts.forEach((part, i) => {
    part.name = ["halo", "line", "foot", "mark"][i];
    part.layers.set(GUIDE_LAYER);
    part.frustumCulled = false;
    part.renderOrder = 1000 + i;
    group.add(part);
  });

  return {
    group,
    place(centre, top) {
      mark.position.copy(centre);
      foot.position.set(centre.x, 0, centre.z);
      for (const stroke of [halo, line]) {
        stroke.position.set(centre.x, 0, centre.z);
        stroke.scale.y = top;
      }
    },
    setTheme(theme) {
      shared.ink.value = raw(INK[theme]);
      shared.paper.value = raw(PAPER[theme]);
      line.material.color.setHex(INK[theme]);
      halo.material.color.setHex(PAPER[theme]);
    },
    dispose() {
      geometry.dispose();
      for (const part of parts) part.material.dispose();
      for (const part of [mark, foot]) part.geometry.dispose();
    },
  };
}
