// What stands behind and under the figure: the background in the colours of the theme, and the floor.
import * as THREE from "three";

export const THEMES = ["light", "dark"] as const;
export const FLOORS = ["off", "grid"] as const;
export const BACKGROUNDS = ["plain", "horizon"] as const;
export type Theme = (typeof THEMES)[number];
export type Floor = (typeof FLOORS)[number];
export type Background = (typeof BACKGROUNDS)[number];

export interface Look {
  theme: Theme;
  floor: Floor;
  background: Background;
}

/** The picture of the verification shots, and of every view from before there were themes and scene options. */
export const REFERENCE: Look = { theme: "light", floor: "off", background: "plain" };

/**
 * The three.js layer of floor and sky. Only the view's own pass draws it (engine/view.ts), so picking,
 * which draws the scene with its own materials, never meets them.
 */
export const BACKDROP_LAYER = 1;

/** The plain background: --stage in app.css. */
export const STAGE: Record<Theme, number> = { light: 0xe9ebee, dark: 0x121416 };

// The sky runs from `haze` at the horizon up to the stage colour, the ground from `far` at the horizon
// down to `near`. The floor has lines in `grid`: every 10 cm at the opacity `fine`, every metre at `coarse`.
const TONES: Record<Theme, Record<"haze" | "far" | "near" | "grid" | "fine" | "coarse", number>> = {
  light: { haze: 0xf6f7f8, far: 0xe6e8ec, near: 0xd9dce1, grid: 0x1c2126, fine: 0.2, coarse: 0.42 },
  dark: { haze: 0x24282d, far: 0x1a1d20, near: 0x0c0d0f, grid: 0xe6e8eb, fine: 0.16, coarse: 0.36 },
};
const REACH = 6; // metres from the origin at which the floor has faded out

// The shaders write display colours as they are: no lighting, no tone mapping, no colour conversion.
const raw = (hex: number) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);

const SKY_VERTEX = /* glsl */ `
  uniform mat4 toWorld; // from clip space
  varying vec3 ray;
  void main() {
    vec4 near = toWorld * vec4(position.xy, -1.0, 1.0);
    vec4 far = toWorld * vec4(position.xy, 1.0, 1.0);
    ray = far.xyz / far.w - near.xyz / near.w; // through this pixel, for either kind of camera
    gl_Position = vec4(position.xy, 1.0, 1.0);
  }
`;

const SKY_FRAGMENT = /* glsl */ `
  uniform vec3 zenith;
  uniform vec3 haze;
  uniform vec3 far;
  uniform vec3 near;
  varying vec3 ray;
  void main() {
    float up = normalize(ray).y; // sine of the angle above the horizon
    vec3 sky = mix(haze, zenith, smoothstep(0.0, 0.3, up));
    vec3 ground = mix(far, near, smoothstep(0.0, 0.45, -up));
    vec3 color = mix(ground, sky, smoothstep(-0.012, 0.012, up));
    // a pinch of noise, or a gradient this soft shows as bands
    color += (fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) - 0.5) / 255.0;
    gl_FragColor = vec4(color, 1.0);
  }
`;

const FLOOR_VERTEX = /* glsl */ `
  varying vec2 at; // metres on the floor
  void main() {
    vec4 world = modelMatrix * vec4(position, 1.0);
    at = world.xz;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

// The lines follow Ben Golus, "The Best Darn Grid Shader (Yet)": a line is never drawn thinner than a
// pixel but fainter instead, and where the lines crowd together they settle into their average. That
// keeps them steady and free of moiré at any distance and angle. Close up they stay hairlines.
const FLOOR_FRAGMENT = /* glsl */ `
  uniform vec3 color;
  uniform float fine;
  uniform float coarse;
  uniform float reach;
  varying vec2 at;

  // share of the pixel covered by lines one unit of p apart: width units wide, but at most so many pixels
  float lines(vec2 p, float width, float most) {
    vec2 pixel = vec2(length(vec2(dFdx(p.x), dFdy(p.x))), length(vec2(dFdx(p.y), dFdy(p.y))));
    vec2 wide = min(vec2(width), pixel * most);
    vec2 drawn = clamp(wide, pixel, vec2(0.5));
    vec2 soft = pixel * 1.5;
    vec2 off = 1.0 - abs(fract(p) * 2.0 - 1.0); // 0 on a line, 1 halfway to the next
    vec2 cover = smoothstep(drawn + soft, drawn - soft, off) * clamp(wide / drawn, 0.0, 1.0);
    cover = mix(cover, wide, clamp(pixel * 2.0 - 1.0, 0.0, 1.0));
    return mix(cover.x, 1.0, cover.y);
  }

  void main() {
    float fade = 1.0 - smoothstep(0.0, reach, length(at));
    float alpha = max(fine * lines(at * 10.0, 0.02, 1.25), coarse * lines(at, 0.004, 2.0)) * fade * fade;
    gl_FragColor = vec4(color, alpha);
  }
`;

export interface Backdrop {
  set(look: Look): void;
}

/** Adds background, sky and floor to the scene, in the reference look until `set` says otherwise. */
export function createBackdrop(scene: THREE.Scene): Backdrop {
  const background = new THREE.Color(STAGE.light);
  scene.background = background;

  // One triangle over the whole picture, drawn first: the colour of each pixel follows its view ray.
  const skyUniforms = {
    toWorld: { value: new THREE.Matrix4() },
    zenith: { value: raw(0) },
    haze: { value: raw(0) },
    far: { value: raw(0) },
    near: { value: raw(0) },
  };
  const sky = new THREE.Mesh(
    new THREE.BufferGeometry().setAttribute(
      "position",
      new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3),
    ),
    new THREE.ShaderMaterial({
      uniforms: skyUniforms,
      vertexShader: SKY_VERTEX,
      fragmentShader: SKY_FRAGMENT,
      depthTest: false,
      depthWrite: false,
    }),
  );
  sky.renderOrder = -1;
  sky.onBeforeRender = (_renderer, _scene, camera) =>
    skyUniforms.toWorld.value.multiplyMatrices(camera.matrixWorld, camera.projectionMatrixInverse);

  // The floor lies at height 0, where the poses are set down. It is drawn after everything solid and
  // before the x-ray veils (render order 10 and up, engine/model.ts), which then lie over it as well.
  const floorUniforms = { color: { value: raw(0) }, fine: { value: 0 }, coarse: { value: 0 }, reach: { value: REACH } };
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(2 * REACH, 2 * REACH).rotateX(-Math.PI / 2),
    new THREE.ShaderMaterial({
      uniforms: floorUniforms,
      vertexShader: FLOOR_VERTEX,
      fragmentShader: FLOOR_FRAGMENT,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    }),
  );
  floor.renderOrder = 1;

  for (const mesh of [sky, floor]) {
    mesh.frustumCulled = false;
    mesh.visible = false;
    mesh.layers.set(BACKDROP_LAYER);
    scene.add(mesh);
  }

  return {
    set(look) {
      const tones = TONES[look.theme];
      background.setHex(STAGE[look.theme]);
      sky.visible = look.background === "horizon";
      skyUniforms.zenith.value = raw(STAGE[look.theme]);
      for (const part of ["haze", "far", "near"] as const) skyUniforms[part].value = raw(tones[part]);
      floor.visible = look.floor === "grid";
      floorUniforms.color.value = raw(tones.grid);
      floorUniforms.fine.value = tones.fine;
      floorUniforms.coarse.value = tones.coarse;
    },
  };
}
