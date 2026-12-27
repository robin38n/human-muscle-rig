// What stands behind and under the figure: a wall and a floor in the colours of the theme, without an edge between them, as
// the cove of a photographer's studio; on the floor the shadow of what stands there, and a grid to measure by.
import * as THREE from "three";
import { fullTriangle } from "./aside";
import type { Shading } from "./occlusion";
import { SHADED } from "./shade";

export const THEMES = ["light", "dark"] as const;
export const FLOORS = ["off", "shadow", "grid"] as const;
export const BACKGROUNDS = ["plain", "horizon"] as const;
export type Theme = (typeof THEMES)[number];
/** No floor, its shadows alone, or with a grid. */
export type Floor = (typeof FLOORS)[number];
/** One colour, or the studio ("horizon" by the name states have it by). */
export type Background = (typeof BACKGROUNDS)[number];

export interface Look {
  theme: Theme;
  floor: Floor;
  background: Background;
  shading: Shading;
}

/**
 * The picture of the verification shots, and of every view from before there were themes and scene options: with the shade
 * that is baked into the model, which is what they check and what an app shows.
 */
export const REFERENCE: Look = { theme: "light", floor: "off", background: "plain", shading: "baked" };

/**
 * The three.js layer of wall and floor. Only the view's own pass draws it (engine/view.ts), so picking,
 * which draws the scene with its own materials, never meets them.
 */
export const BACKDROP_LAYER = 1;

/** The plain background: --stage in styles/base.css. */
export const STAGE: Record<Theme, number> = { light: 0xe9ebee, dark: 0x121416 };

// The studio: `top` is the wall high up, `glow` where it meets the floor, which is `lit` round the figure and goes over into
// the glow with the distance. The shadow is in `shade`, as dark as `depth` says; the lines of the grid are in `ink`, those
// a metre apart at the opacity `coarse`, the ones between them at `fine`.
type Tones = Record<"top" | "glow" | "lit" | "shade" | "ink" | "depth" | "coarse" | "fine", number>;
export const TONES: Record<Theme, Tones> = {
  light: { top: 0xd6dae0, glow: 0xeceef1, lit: 0xf5f6f8, shade: 0x2a3038, ink: 0x1c2126, depth: 0.7, coarse: 0.24, fine: 0.11 }, // prettier-ignore
  dark: { top: 0x0c0e10, glow: 0x1d2125, lit: 0x2a2f35, shade: 0x020303, ink: 0xe6e8eb, depth: 0.86, coarse: 0.2, fine: 0.09 }, // prettier-ignore
};

// The shaders write display colours as they are: no lighting, no tone mapping, no colour conversion.
export const raw = (hex: number) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);

const VERTEX = /* glsl */ `
  uniform mat4 toWorld; // from clip space
  varying vec3 from;
  varying vec3 ray;
  varying vec2 pane;
  void main() {
    vec4 near = toWorld * vec4(position.xy, -1.0, 1.0);
    vec4 far = toWorld * vec4(position.xy, 1.0, 1.0);
    from = near.xyz / near.w;
    ray = far.xyz / far.w - from; // through this pixel, for either kind of camera
    pane = position.xy;
    gl_Position = vec4(position.xy, 1.0, 1.0);
  }
`;

// The lines follow Ben Golus, "The Best Darn Grid Shader (Yet)": a line is never drawn thinner than a pixel but fainter
// instead, and where the lines crowd together they settle into their average. That keeps them steady and free of moiré at
// any distance and angle. Close up they stay hairlines, and finer ones come between them.
const FRAGMENT = /* glsl */ `
  uniform float studio; // 1, or 0 for the plain colour
  uniform float ground; // 1 with a floor
  uniform vec3 stage;
  uniform vec3 top;
  uniform vec3 glow;
  uniform vec3 lit;
  uniform vec3 shade;
  uniform vec3 ink;
  uniform float depth;
  uniform float coarse;
  uniform float fine;
  uniform vec2 middle; // where the figure stands
  uniform sampler2D shadow; // by height (shade.ts), on a square
  uniform vec2 shaded; // round this place
  varying vec3 from;
  varying vec3 ray;
  varying vec2 pane;

  // share of the pixel covered by lines one unit of p apart, about so many pixels wide
  float lines(vec2 p, vec2 pixel, float most) {
    vec2 drawn = clamp(pixel * most, pixel, vec2(0.5));
    vec2 soft = pixel * 1.5;
    vec2 off = 1.0 - abs(fract(p) * 2.0 - 1.0); // 0 on a line, 1 halfway to the next
    vec2 cover = smoothstep(drawn + soft, drawn - soft, off);
    cover = mix(cover, drawn, clamp(pixel * 2.0 - 1.0, 0.0, 1.0));
    return mix(cover.x, 1.0, cover.y);
  }

  // the shadow at a place of the square that lies so many metres farther on from the light
  vec4 fallen(vec2 place, float by) {
    vec2 at = place - vec2(0.45, -0.9) * by / (2.0 * ${SHADED.toFixed(1)});
    vec2 inside = step(vec2(0.0), at) * step(at, vec2(1.0));
    return textureLod(shadow, at, 0.0) * inside.x * inside.y;
  }

  void main() {
    vec3 way = normalize(ray);
    // the wall, brightest behind the figure
    vec3 wall = mix(glow, top, smoothstep(0.0, 0.75, way.y + 0.10 * dot(pane, pane)));
    vec3 color = mix(stage, wall, studio);

    // the floor at height 0, for a camera above it that looks down
    float down = min(ray.y, -1e-5);
    vec2 at = from.xz - ray.xz * (from.y / down);
    vec2 pixel = vec2(length(vec2(dFdx(at.x), dFdy(at.x))), length(vec2(dFdx(at.y), dFdy(at.y)))); // metres
    float away = length(at - middle);
    float over = smoothstep(0.0, 0.02, from.y) * step(ray.y, -1e-5);
    color = mix(color, mix(glow, lit, exp(-away * away / 5.0)), studio * over);

    vec2 place = (at - shaded) / (2.0 * ${SHADED.toFixed(1)}) + 0.5;
    if (ground > 0.0 && over > 0.0) {
      // the light comes from the front and the left: what is higher throws its shadow farther back
      vec4 dark = vec4(
        fallen(place, 0.0).r * 0.97,
        fallen(place, 0.025).g * 0.68,
        fallen(place, 0.1).b * 0.45,
        fallen(place, 0.34).a * 0.42
      );
      vec4 light = 1.0 - dark;
      color = mix(color, shade, (1.0 - light.r * light.g * light.b * light.a) * depth * over);
      // a centimetre, ten, a metre: each set of lines where there is room between them
      vec3 room = 1.0 / (max(pixel.x, pixel.y) * vec3(100.0, 10.0, 1.0)); // pixels from line to line
      vec3 clear = smoothstep(vec3(6.0), vec3(18.0), room);
      float net = coarse * lines(at, pixel, 1.6) * clear.z;
      net = max(net, fine * lines(at * 10.0, pixel * 10.0, 1.2) * clear.y);
      net = max(net, fine * 0.7 * lines(at * 100.0, pixel * 100.0, 1.0) * clear.x);
      float fade = 1.0 - smoothstep(0.8, 5.0, away);
      color = mix(color, ink, net * fade * fade * over);
    }

    // a pinch of noise, or a gradient this soft shows as bands
    float grain = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    color += (grain - 0.5) / 255.0;
    gl_FragColor = vec4(color, 1.0);
  }
`;

export interface Backdrop {
  set(look: Look): void;
  /** Where the figure stands on the floor: what is lit there, and the grid round it, go with it. */
  stand(x: number, z: number): void;
  /** Whether the floor shows a shadow. */
  readonly shaded: boolean;
  /** The shadow to show, on the square round a place. */
  setShadow(texture: THREE.Texture, at: [x: number, z: number]): void;
}

/** Adds background, wall and floor to the scene, in the reference look until `set` says otherwise. */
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
  // One triangle over the whole picture, drawn before everything: the colour of each pixel follows its view ray.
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
