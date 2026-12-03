// The centre of mass of a posed figure, and the guide drawn at it: a mark and a plumb line from the floor up past the
// figure, over the body (viewer/DESIGN.md, "Centre of mass").
import * as THREE from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import type { Theme } from "./backdrop";
import type { Meta } from "./meta";
import type { Rig } from "./rig";

export const CENTRES = ["off", "on"] as const;
export type Centre = (typeof CENTRES)[number];

/** The three.js layer of the guide: only the view's own pass draws it (engine/view.ts), so picking never meets it. */
export const GUIDE_LAYER = 2;

/** A segment of the body: its share of the mass, the joint that carries its centre, and the centre's offset from it at rest. */
export interface Segment {
  joint: number;
  share: number;
  offset: THREE.Vector3;
}

/** The metadata's `masses` on a rig; none where the metadata lists none. */
export function segmentsOf(meta: Meta, rig: Rig): Segment[] {
  return (meta.masses ?? []).map((m) => ({
    joint: rig.index.get(m.joint)!,
    share: m.share,
    offset: new THREE.Vector3(...m.offset),
  }));
}

const _at = new THREE.Vector3();

/**
 * The centre of mass of a posed figure (`world`: `Rig.world`): each segment's centre, carried by its joint, weighted by
 * its share, as `Mass.centre` of pipeline/balance.py finds it.
 */
export function centreOfMass(segments: Segment[], world: ReturnType<Rig["world"]>, out = new THREE.Vector3()) {
  out.set(0, 0, 0);
  let total = 0;
  for (const { joint, share, offset } of segments) {
    out.addScaledVector(_at.copy(offset).applyQuaternion(world.rotation[joint]).add(world.position[joint]), share);
    total += share;
  }
  return total ? out.divideScalar(total) : out;
}

// The guide is ink with a halo of paper, so that it reads on the figure and on the stage in both themes: ink is --ink
// of src/styles/base.css, paper the light theme's --surface and the dark one's --stage (src/look.test.ts holds them).
export const INK: Record<Theme, number> = { light: 0x1c2126, dark: 0xe6e8eb };
export const PAPER: Record<Theme, number> = { light: 0xffffff, dark: 0x121416 };

const LINE = 1.5; // pixels
const HALO = 4.5; // pixels, the line with the paper round it
const MARK = 16; // pixels across
const FOOT = 7; // where the line meets the floor
const TOP = 0.25; // metres of line above the highest joint

// The shaders write display colours as they are, like the floor's (engine/backdrop.ts).
const raw = (hex: number) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);

const DOT_VERTEX = /* glsl */ `
  uniform float size; // CSS pixels across
  uniform float pixels; // device pixels to a CSS pixel
  void main() {
    gl_PointSize = size * pixels;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

// A disc of ink with a ring and a halo of paper round it; the mark's inside is the usual sign of a centre of mass, a
// disc in quarters of ink and paper.
const DOT_FRAGMENT = /* glsl */ `
  uniform vec3 ink;
  uniform vec3 paper;
  uniform float quartered;
  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    float edge = fwidth(r);
    float disc = 1.0 - smoothstep(1.0 - edge, 1.0, r);
    if (disc <= 0.0) discard;
    // quarters of ink and paper, blended along their seams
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
  /** The mark at `centre`, the line from the floor (height 0) up to `top`; the figure stands at the world's origin. */
  place(centre: THREE.Vector3, top: number): void;
  setTheme(theme: Theme): void;
  dispose(): void;
}

/** Height of the line's end: a little over the highest joint of `world`. */
export function guideTop(world: ReturnType<Rig["world"]>): number {
  let top = 0;
  for (const p of world.position) top = Math.max(top, p.y);
  return top + TOP;
}

/**
 * A mark and a plumb line, on a layer of their own, drawn last and without depth, so that they show through the
 * body: four draw calls and nothing to compute but their places.
 */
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

  // one line from the origin up one unit, stretched to its height when placed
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
  const parts = [halo, line, foot, mark]; // the order they are drawn in
  parts.forEach((part, i) => {
    part.name = ["halo", "line", "foot", "mark"][i];
    part.layers.set(GUIDE_LAYER);
    part.frustumCulled = false;
    part.renderOrder = 1000 + i; // after the veils of the x-ray view (engine/model.ts)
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
