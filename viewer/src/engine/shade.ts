import * as THREE from "three";
import { aside, everyPixel } from "./aside";
import { SHADE_LAYER, sample } from "./model";

export const SHADED = 2;
const PIXELS = 512;
const PHONE_PIXELS = 256;

const CAST_VERTEX = `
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

const CAST_FRAGMENT = `
  varying float height;
  void main() {
    gl_FragColor = 1.0 - smoothstep(vec4(0.0, 0.02, 0.12, 0.45), vec4(0.05, 0.24, 0.85, 2.5), vec4(height));
  }
`;

const BLUR_FRAGMENT = `
  uniform sampler2D map;
  uniform vec2 way;
  uniform float pixels;
  varying vec2 at;
  void main() {
    vec4 wide = vec4(max(0.007, 0.9 / pixels), 0.05, 0.15, 0.4);
    vec4 sum = vec4(0.0);
    float all = 0.0;
    vec4 from = log2(max(wide * pixels / 2.4, 1.0));
    for (int i = -6; i <= 6; i++) {
      float x = float(i) / 2.4;
      float share = exp(-0.5 * x * x);
      sum += share * vec4(
        textureLod(map, at + way * wide.r * x, from.r).r,
        textureLod(map, at + way * wide.g * x, from.g).g,
        textureLod(map, at + way * wide.b * x, from.b).b,
        textureLod(map, at + way * wide.a * x, from.a).a
      );
      all += share;
    }
    gl_FragColor = sum / all;
  }
`;

export interface Shade {
  readonly texture: THREE.Texture;
  draw(scene: THREE.Scene, x: number, z: number): [x: number, z: number];
  dispose(): void;
}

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
  eye.up.set(0, 0, 1);
  eye.layers.set(SHADE_LAYER);
  const casts = new THREE.ShaderMaterial({
    vertexShader: CAST_VERTEX,
    fragmentShader: CAST_FRAGMENT,
    blending: THREE.CustomBlending,
    blendEquation: THREE.MaxEquation,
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
  const blur = everyPixel(uniforms, BLUR_FRAGMENT);

  const figure = sample(casts);
  renderer.setRenderTarget(cast);
  for (const drawn of [figure, new THREE.Mesh(figure.geometry, casts), blur]) renderer.compile(drawn, eye);
  renderer.setRenderTarget(null);

  return {
    texture: along.texture,
    draw(scene, x, z) {
      const step = (2 * SHADED) / pixels;
      const at: [number, number] = [Math.round(x / step) * step, Math.round(z / step) * step];
      eye.position.set(at[0], -0.1, at[1]);
      eye.lookAt(at[0], 1, at[1]);
      aside(renderer, scene, casts, () => {
        renderer.setRenderTarget(cast);
        renderer.render(scene, eye);
        for (const [from, to, wx, wy] of [
          [cast, across, 1, 0],
          [across, along, 0, 1],
        ] as const) {
          uniforms.map.value = from.texture;
          uniforms.way.value.set(wx, wy).divideScalar(2 * SHADED);
          renderer.setRenderTarget(to);
          renderer.render(blur, eye);
        }
      });
      return at;
    },
    dispose() {
      for (const target of [cast, across, along]) target.dispose();
      casts.dispose();
      blur.dispose();
    },
  };
}
