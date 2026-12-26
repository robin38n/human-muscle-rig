// The shadow that what stands on the floor throws on it, as under a wide sky: dark and sharp where something touches the
// floor, wide and faint under what is high above it. Seen from below, everything over the floor is drawn once into a small
// picture whose four channels tell what is lower than four heights; each is then blurred as far as a shadow from that
// height spreads. The floor (backdrop.ts) puts them together.
import * as THREE from "three";
import { SHADE_LAYER, sample } from "./model";

/** Metres from the middle of the shaded square to its sides: more than a body reaches from its own middle. */
export const SHADED = 2;
const PIXELS = 512; // along a side of the square
const PHONE_PIXELS = 256;

export const fullTriangle = () =>
  new THREE.BufferGeometry().setAttribute(
    "position",
    new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3),
  );

const CAST_VERTEX = /* glsl */ `
  #include <common>
  #include <skinning_pars_vertex>
  varying float height;
  void main() {
    #include <skinbase_vertex>
    #include <begin_vertex>
    #include <skinning_vertex>
    vec4 world = modelMatrix * vec4(transformed, 1.0);
    height = world.y;
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

// how much of each channel something at a height is: in none of them at once, so that a foot that is lifted fades out
const CAST_FRAGMENT = /* glsl */ `
  varying float height;
  void main() {
    gl_FragColor = 1.0 - smoothstep(vec4(0.0, 0.02, 0.12, 0.45), vec4(0.05, 0.24, 0.85, 2.5), vec4(height));
  }
`;

const BLUR_VERTEX = /* glsl */ `
  varying vec2 at;
  void main() {
    at = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

// a normal distribution as wide as each channel asks for, along one way; what is taken for the wide ones comes from the
// smaller copies of the picture, as they step over many of its pixels
const BLUR_FRAGMENT = /* glsl */ `
  uniform sampler2D map;
  uniform vec2 way; // one metre along it, in the picture
  uniform float pixels; // to a metre
  varying vec2 at;
  const vec4 WIDE = vec4(0.012, 0.05, 0.15, 0.4); // metres
  void main() {
    vec4 sum = vec4(0.0);
    float all = 0.0;
    vec4 from = log2(max(WIDE * pixels / 2.4, 1.0));
    for (int i = -6; i <= 6; i++) {
      float x = float(i) / 2.4;
      float share = exp(-0.5 * x * x);
      sum += share * vec4(
        textureLod(map, at + way * WIDE.r * x, from.r).r,
        textureLod(map, at + way * WIDE.g * x, from.g).g,
        textureLod(map, at + way * WIDE.b * x, from.b).b,
        textureLod(map, at + way * WIDE.a * x, from.a).a
      );
      all += share;
    }
    gl_FragColor = sum / all;
  }
`;

export interface Shade {
  /** The shadow by height, on a square of `SHADED` metres either way round the place drawn last. */
  readonly texture: THREE.Texture;
  /** Draw the shadow of what is on in the scene, round a place of the floor; where that comes to lie is told. */
  draw(scene: THREE.Scene, x: number, z: number): [x: number, z: number];
  dispose(): void;
}

/** Its programs are made from here on, while the page goes on. */
export function createShade(renderer: THREE.WebGLRenderer): Shade {
  const pixels = matchMedia("(pointer: coarse)").matches ? PHONE_PIXELS : PIXELS;
  const picture = () =>
    new THREE.WebGLRenderTarget(pixels, pixels, {
      depthBuffer: false,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
    });
  const [cast, across, along] = [picture(), picture(), picture()];

  const eye = new THREE.OrthographicCamera(-SHADED, SHADED, SHADED, -SHADED, 0, 4);
  eye.up.set(0, 0, 1); // the picture's right is the world's +X, its top +Z
  eye.layers.set(SHADE_LAYER);
  const casts = new THREE.ShaderMaterial({
    vertexShader: CAST_VERTEX,
    fragmentShader: CAST_FRAGMENT,
    blending: THREE.CustomBlending,
    blendEquation: THREE.MaxEquation, // of what lies over one place of the floor, the lowest counts
    blendSrc: THREE.OneFactor,
    blendDst: THREE.OneFactor,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  const uniforms = {
    map: { value: null as THREE.Texture | null },
    way: { value: new THREE.Vector2() },
    pixels: { value: pixels / (2 * SHADED) },
  };
  const blur = new THREE.Mesh(
    fullTriangle(),
    new THREE.ShaderMaterial({
      uniforms,
      vertexShader: BLUR_VERTEX,
      fragmentShader: BLUR_FRAGMENT,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
    }),
  );
  blur.frustumCulled = false;
  blur.layers.set(SHADE_LAYER);
  const flat = new THREE.Scene().add(blur);
  const clear = new THREE.Color();

  const figure = sample(casts);
  renderer.setRenderTarget(cast); // a program is made for what it draws into
  for (const drawn of [figure, new THREE.Mesh(figure.geometry, casts), flat]) renderer.compile(drawn, eye);
  renderer.setRenderTarget(null);

  return {
    texture: along.texture,
    draw(scene, x, z) {
      // on whole pixels, or the edges of the shadow would crawl as the square goes with the figure
      const step = (2 * SHADED) / pixels;
      const at: [number, number] = [Math.round(x / step) * step, Math.round(z / step) * step];
      eye.position.set(at[0], -0.1, at[1]);
      eye.lookAt(at[0], 1, at[1]);
      const { background, overrideMaterial } = scene;
      const alpha = renderer.getClearAlpha();
      renderer.getClearColor(clear);
      try {
        [scene.background, scene.overrideMaterial] = [null, casts];
        renderer.setClearColor(0x000000, 0);
        renderer.setRenderTarget(cast);
        renderer.render(scene, eye);
        for (const [from, to, wx, wy] of [
          [cast, across, 1, 0],
          [across, along, 0, 1],
        ] as const) {
          uniforms.map.value = from.texture;
          uniforms.way.value.set(wx, wy).divideScalar(2 * SHADED);
          renderer.setRenderTarget(to);
          renderer.render(flat, eye);
        }
      } finally {
        renderer.setRenderTarget(null);
        renderer.setClearColor(clear, alpha);
        Object.assign(scene, { background, overrideMaterial });
      }
      return at;
    },
    dispose() {
      for (const target of [cast, across, along]) target.dispose();
      casts.dispose();
      blur.geometry.dispose();
      blur.material.dispose();
    },
  };
}
