import * as THREE from "three";

export const shade = {
  shadeOn: { value: 0 },
  shadePicture: { value: null as THREE.Texture | null },
  shadeDepth: { value: null as THREE.Texture | null },
  shadeSize: { value: new THREE.Vector2() },
  shadePane: { value: new THREE.Vector4() },
  shadeLens: { value: new THREE.Vector4() },
  shadePixel: { value: new THREE.Vector2() },
};

export const METRES = `
  float metres(float d, vec4 lens) {
    float ndc = d * 2.0 - 1.0;
    return (lens.y - ndc * lens.w) / (ndc * lens.z - lens.x);
  }
`;

const TAKE = `
  uniform float shadeOn;
  uniform sampler2D shadePicture;
  uniform highp sampler2D shadeDepth;
  uniform vec2 shadeSize;
  uniform vec4 shadePane;
  uniform vec4 shadeLens;
  uniform vec2 shadePixel;
  ${METRES}
  vec2 shadeAt(ivec2 p) {
    float apart = abs(metres(texelFetch(shadeDepth, p, 0).r, shadeLens) + vViewPosition.z);
    float close = 0.002 + 2.0 * (shadePixel.x * vViewPosition.z + shadePixel.y);
    return vec2(texelFetch(shadePicture, p, 0).r, exp(-apart / close));
  }
  float shadeHere(float baked) {
    vec2 at = (gl_FragCoord.xy - shadePane.xy) * shadePane.zw - 0.5;
    ivec2 last = ivec2(shadeSize) - 1;
    vec2 part = fract(at);
    float sum = 0.0;
    float all = 0.0;
    for (int i = 0; i < 4; i++) {
      ivec2 corner = ivec2(i % 2, i / 2);
      vec2 near = mix(1.0 - part, part, vec2(corner));
      if (near.x * near.y < 0.01) continue;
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

const READ = `
  vec2 cell = vMapUv;
  if (shadeOn > 0.5) {
    float rows = float(textureSize(map, 0).y);
    cell.y = (0.5 + (rows - 1.0) * shadeHere((cell.y * rows - 0.5) / (rows - 1.0))) / rows;
  }
`;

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
