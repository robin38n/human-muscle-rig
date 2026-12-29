import * as THREE from "three";
import { fullTriangle } from "./aside";
import type { Shading } from "./occlusion";
import { SHADED } from "./shade";

export const THEMES = ["light", "dark"] as const;
export const FLOORS = ["off", "shadow", "grid"] as const;
export const BACKGROUNDS = ["plain", "horizon"] as const;
export type Theme = (typeof THEMES)[number];
export type Floor = (typeof FLOORS)[number];
export type Background = (typeof BACKGROUNDS)[number];

export interface Look {
  theme: Theme;
  floor: Floor;
  background: Background;
  shading: Shading;
}

export const REFERENCE: Look = { theme: "light", floor: "off", background: "plain", shading: "baked" };

export const BACKDROP_LAYER = 1;

export const STAGE: Record<Theme, number> = { light: 0xe9ebee, dark: 0x121416 };

type Tones = Record<"top" | "glow" | "lit" | "shade" | "ink" | "depth" | "coarse" | "fine", number>;
export const TONES: Record<Theme, Tones> = {
  light: { top: 0xd6dae0, glow: 0xeceef1, lit: 0xf5f6f8, shade: 0x2a3038, ink: 0x1c2126, depth: 0.7, coarse: 0.24, fine: 0.11 }, // prettier-ignore
  dark: { top: 0x0c0e10, glow: 0x1d2125, lit: 0x2a2f35, shade: 0x020303, ink: 0xe6e8eb, depth: 0.86, coarse: 0.2, fine: 0.09 }, // prettier-ignore
};

export const raw = (hex: number) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);

const VERTEX = `
  uniform mat4 toWorld;
  varying vec3 from;
  varying vec3 ray;
  varying vec2 pane;
  void main() {
    vec4 near = toWorld * vec4(position.xy, -1.0, 1.0);
    vec4 far = toWorld * vec4(position.xy, 1.0, 1.0);
    from = near.xyz / near.w;
    ray = far.xyz / far.w - from;
    pane = position.xy;
    gl_Position = vec4(position.xy, 1.0, 1.0);
  }
`;

const FRAGMENT = `
  uniform float studio;
  uniform float ground;
  uniform vec3 stage;
  uniform vec3 top;
  uniform vec3 glow;
  uniform vec3 lit;
  uniform vec3 shade;
  uniform vec3 ink;
  uniform float depth;
  uniform float coarse;
  uniform float fine;
  uniform vec2 middle;
  uniform sampler2D shadow;
  uniform vec2 shaded;
  varying vec3 from;
  varying vec3 ray;
  varying vec2 pane;

  float lines(vec2 p, vec2 pixel, float most) {
    vec2 drawn = clamp(pixel * most, pixel, vec2(0.5));
    vec2 soft = pixel * 1.5;
    vec2 off = 1.0 - abs(fract(p) * 2.0 - 1.0);
    vec2 cover = smoothstep(drawn + soft, drawn - soft, off);
    cover = mix(cover, drawn, clamp(pixel * 2.0 - 1.0, 0.0, 1.0));
    return mix(cover.x, 1.0, cover.y);
  }

  vec4 fallen(vec2 place, float by) {
    vec2 at = place - vec2(0.45, -0.9) * by / (2.0 * ${SHADED.toFixed(1)});
    vec2 inside = step(vec2(0.0), at) * step(at, vec2(1.0));
    return textureLod(shadow, at, 0.0) * inside.x * inside.y;
  }

  void main() {
    vec3 way = normalize(ray);
    vec3 wall = mix(glow, top, smoothstep(0.0, 0.75, way.y + 0.10 * dot(pane, pane)));
    vec3 color = mix(stage, wall, studio);

    float down = min(ray.y, -1e-5);
    vec2 at = from.xz - ray.xz * (from.y / down);
    vec2 pixel = vec2(length(vec2(dFdx(at.x), dFdy(at.x))), length(vec2(dFdx(at.y), dFdy(at.y))));
    float away = length(at - middle);
    float over = smoothstep(0.0, 0.02, from.y) * step(ray.y, -1e-5);
    color = mix(color, mix(glow, lit, exp(-away * away / 5.0)), studio * over);

    vec2 place = (at - shaded) / (2.0 * ${SHADED.toFixed(1)}) + 0.5;
    if (ground > 0.0 && over > 0.0) {
      vec4 dark = vec4(
        fallen(place, 0.0).r * 0.97,
        fallen(place, 0.025).g * 0.68,
        fallen(place, 0.1).b * 0.45,
        fallen(place, 0.34).a * 0.42
      );
      vec4 light = 1.0 - dark;
      color = mix(color, shade, (1.0 - light.r * light.g * light.b * light.a) * depth * over);
      vec3 room = 1.0 / (max(pixel.x, pixel.y) * vec3(100.0, 10.0, 1.0));
      vec3 clear = smoothstep(vec3(6.0), vec3(18.0), room);
      float net = coarse * lines(at, pixel, 1.6) * clear.z;
      net = max(net, fine * lines(at * 10.0, pixel * 10.0, 1.2) * clear.y);
      net = max(net, fine * 0.7 * lines(at * 100.0, pixel * 100.0, 1.0) * clear.x);
      float fade = 1.0 - smoothstep(0.8, 5.0, away);
      color = mix(color, ink, net * fade * fade * over);
    }

    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    color += (grain - 0.5) / 255.0;
    gl_FragColor = vec4(color, 1.0);
  }
`;

export interface Backdrop {
  set(look: Look): void;
  stand(x: number, z: number): void;
  readonly shaded: boolean;
  setShadow(texture: THREE.Texture, at: [x: number, z: number]): void;
}

export function createBackdrop(scene: THREE.Scene): Backdrop {
  const background = new THREE.Color(STAGE.light);
  scene.background = background;

  const tone = () => ({ value: raw(0) });
  const uniforms = {
    toWorld: { value: new THREE.Matrix4() },
    studio: { value: 0 },
    ground: { value: 0 },
    stage: tone(),
    ...{ top: tone(), glow: tone(), lit: tone(), shade: tone(), ink: tone() },
    ...{ depth: { value: 0 }, coarse: { value: 0 }, fine: { value: 0 } },
    middle: { value: new THREE.Vector2() },
    shadow: { value: null as THREE.Texture | null },
    shaded: { value: new THREE.Vector2() },
  };
  const mesh = new THREE.Mesh(
    fullTriangle(),
    new THREE.ShaderMaterial({
      uniforms,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      depthTest: false,
      depthWrite: false,
    }),
  );
  mesh.renderOrder = -1;
  mesh.onBeforeRender = (_renderer, _scene, camera) =>
    uniforms.toWorld.value.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);
  mesh.frustumCulled = false;
  mesh.visible = false;
  mesh.layers.set(BACKDROP_LAYER);
  scene.add(mesh);

  return {
    set({ theme, floor, background: behind }) {
      const { depth, coarse, fine, ...tones } = TONES[theme];
      background.setHex(STAGE[theme]);
      mesh.visible = behind === "horizon" || floor !== "off";
      uniforms.studio.value = behind === "horizon" ? 1 : 0;
      uniforms.ground.value = floor === "off" ? 0 : 1;
      uniforms.stage.value = raw(STAGE[theme]);
      for (const [name, hex] of Object.entries(tones)) uniforms[name as keyof typeof tones].value = raw(hex);
      uniforms.depth.value = depth;
      [uniforms.coarse.value, uniforms.fine.value] = floor === "grid" ? [coarse, fine] : [0, 0];
    },
    stand: (x, z) => void uniforms.middle.value.set(x, z),
    get shaded() {
      return uniforms.ground.value > 0;
    },
    setShadow(texture, [x, z]) {
      uniforms.shadow.value = texture;
      uniforms.shaded.value.set(x, z);
    },
  };
}
