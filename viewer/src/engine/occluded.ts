// What the figure's materials take of the shade worked out for the picture (occlusion.ts), in place of the one that is
// baked into the model.
import * as THREE from "three";

/** What they are told of it: one stage draws all figures, so they share it. */
export const shade = {
  shadeOn: { value: 0 }, // 1, or 0 for the baked one
  shadePicture: { value: null as THREE.Texture | null },
  shadeDepth: { value: null as THREE.Texture | null },
  /** How many pixels of it the pane has: the picture may be larger. */
  shadeSize: { value: new THREE.Vector2() },
  /** Where the pane begins on the canvas, and how many pixels of the shade there are to one of its. */
  shadePane: { value: new THREE.Vector4() },
  /** The numbers of the projection that make a depth of the picture one in metres. */
  shadeLens: { value: new THREE.Vector4() },
  /** How many metres a pixel of the shade is wide: so many by metre of depth, and so many at any. */
  shadePixel: { value: new THREE.Vector2() },
};

/** Metres in front of the camera, less than zero, of a depth `d` of a picture (0 to 1). */
export const METRES = /* glsl */ `
  float metres(float d, vec4 lens) {
    float ndc = d * 2.0 - 1.0;
    return (lens.y - ndc * lens.w) / (ndc * lens.z - lens.x);
  }
`;

const TAKE = /* glsl */ `
  uniform float shadeOn;
  uniform sampler2D shadePicture;
  uniform highp sampler2D shadeDepth;
  uniform vec2 shadeSize;
  uniform vec4 shadePane;
  uniform vec4 shadeLens;
  uniform vec2 shadePixel;
  ${METRES}
  // a pixel of its picture, and how much that shows the surface that is here
  vec2 shadeAt(ivec2 p) {
    float apart = abs(metres(texelFetch(shadeDepth, p, 0).r, shadeLens) + vViewPosition.z);
    float close = 0.002 + 2.0 * (shadePixel.x * vViewPosition.z + shadePixel.y); // metres
    return vec2(texelFetch(shadePicture, p, 0).r, exp(-apart / close));
  }
  // The shade here, between the pixels of its picture round this place. Along an outline the canvas has several samples to
  // a pixel and the shade only one, of either side: there it is that of the pixels round it which show the same surface.
  // What none of them shows, a sliver between two pixels, keeps the baked shade.
  float shadeHere(float baked) {
    vec2 at = (gl_FragCoord.xy - shadePane.xy) * shadePane.zw - 0.5;
    ivec2 last = ivec2(shadeSize) - 1;
    vec2 part = fract(at);
    float sum = 0.0;
    float all = 0.0;
    for (int i = 0; i < 4; i++) {
      ivec2 corner = ivec2(i % 2, i / 2);
      vec2 near = mix(1.0 - part, part, vec2(corner));
      if (near.x * near.y < 0.01) continue; // a shade for each pixel lies on it
      vec2 shade = shadeAt(clamp(ivec2(floor(at)) + corner, ivec2(0), last));
      sum += near.x * near.y * shade.y * shade.x;
      all += near.x * near.y * shade.y;
    }
    if (all > 0.4) return sum / all;
    for (int i = 0; i < 9; i++) {
      ivec2 p = clamp(ivec2(floor(at + 0.5)) + ivec2(i % 3, i / 3) - 1, ivec2(0), last);
      vec2 shade = shadeAt(p);
      float share = exp(-1.2 * dot(vec2(p) - at, vec2(p) - at)) * shade.y;
      sum += share * shade.x;
      all += share;
    }
    return mix(baked, sum / max(all, 1e-6), smoothstep(0.01, 0.1, all));
  }
`;

// The palette's rows are its shades, darkest first (`palette.uv` of the metadata): only which row is read changes, so
// highlights, roles and the lift of what is isolated stay as they are painted.
const READ = /* glsl */ `
  vec2 cell = vMapUv;
  if (shadeOn > 0.5) {
    float rows = float(textureSize(map, 0).y);
    cell.y = (0.5 + (rows - 1.0) * shadeHere((cell.y * rows - 0.5) / (rows - 1.0))) / rows;
  }
`;

/** Has a material with the palette as its map take the shade; what it already changes of its program stays. */
export function shaded(material: THREE.MeshStandardMaterial) {
  const before = material.onBeforeCompile;
  const key = material.customProgramCacheKey();
  material.onBeforeCompile = (shader, renderer) => {
    before.call(material, shader, renderer);
    Object.assign(shader.uniforms, shade);
    const read = THREE.ShaderChunk.map_fragment.replace("texture2D( map, vMapUv )", "texture2D( map, cell )");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", () => `#include <common>\n${TAKE}`)
      .replace("#include <map_fragment>", () => READ + read);
  };
  material.customProgramCacheKey = () => `shaded ${key}`;
}
