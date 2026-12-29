import * as THREE from "three";
import { aside, everyPixel } from "./aside";
import { METRES, shade } from "./occluded";
import { sample } from "./model";

export const SHADINGS = ["fine", "coarse", "baked"] as const;
export type Shading = (typeof SHADINGS)[number];

const FACES_VERTEX = `
  #include <common>
  #include <skinning_pars_vertex>
  attribute vec2 structure;
  varying vec3 facing;
  varying float across;
  flat varying vec2 name;
  void main() {
    #include <beginnormal_vertex>
    #include <skinbase_vertex>
    #include <skinnormal_vertex>
    #include <begin_vertex>
    #include <skinning_vertex>
    facing = normalMatrix * objectNormal;
    across = uv.x;
    name = structure;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
  }
`;

const FACES_FRAGMENT = `
  uniform float solid;
  uniform float cut;
  uniform sampler2D palette;
  varying vec3 facing;
  varying float across;
  flat varying vec2 name;
  void main() {
    if (solid < 0.5 || (cut > 0.5 && texture2D(palette, vec2(across, 0.5)).a < 0.5)) discard;
    vec3 n = facing / (abs(facing.x) + abs(facing.y) + abs(facing.z));
    vec2 laid = n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    gl_FragColor = vec4(laid * 0.5 + 0.5, name);
  }
`;

const READ = `
  uniform highp sampler2D depths;
  uniform sampler2D faces;
  uniform vec4 lens;
  uniform vec2 wide;
  uniform bool deep;
  uniform vec2 size;
  uniform float line;
  ${METRES}
  vec3 placeOf(ivec2 p, float z) {
    return vec3(((vec2(p) + 0.5) / size * 2.0 - 1.0) * wide * (deep ? -z : 1.0), z);
  }
  vec3 placeAt(ivec2 p) {
    return placeOf(p, metres(texelFetch(depths, p, 0).r, lens));
  }
  vec3 facingOf(vec4 face) {
    vec2 f = face.xy * 2.0 - 1.0;
    vec3 n = vec3(f, 1.0 - abs(f.x) - abs(f.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
  }
  bool bare(ivec2 p) {
    return texelFetch(depths, p, 0).r == 1.0;
  }
`;

const EACH = 4;

const THIN_FRAGMENT = `
  ${READ}
  void main() {
    ivec2 p = min(ivec2(gl_FragCoord.xy) * ${EACH} + ${EACH / 2}, ivec2(size) - 1);
    float d = bare(p) ? 65535.0 : floor(min(-placeAt(p).z * 4096.0, 65534.0));
    gl_FragColor = vec4(floor(d / 256.0) / 255.0, mod(d, 256.0) / 255.0, texelFetch(faces, p, 0).zw);
  }
`;

const LOOK_FRAGMENT = `
  ${READ}
  uniform sampler2D thin;
  const int TAPS = 16;
  const float NEAR = 0.026;
  const float FAR = 0.09;
  const float WAY = 1.6;
  const float FLUSH = 0.008;
  void main() {
    ivec2 here = ivec2(gl_FragCoord.xy);
    ivec2 last = ivec2(size) - 1;
    if (bare(here)) {
      gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0);
      return;
    }
    vec4 face = texelFetch(faces, here, 0);
    vec3 n = facingOf(face);
    vec3 p = placeAt(here);
    float metre = 0.5 * size.y / (wide.y * (deep ? -p.z : 1.0));
    float far = min(FAR, 0.3 * size.y / metre);
    float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));

    float groove = 0.0;
    float hollow = 0.0;
    for (int i = 0; i < TAPS; i++) {
      float t = (float(i) + 0.5) / float(TAPS);
      float r = far * pow(t, WAY);
      float angle = turn + float(i) * 2.3999632;
      float pixels = max(r * metre, 1.0);
      ivec2 q = here + ivec2(round(pixels * vec2(cos(angle), sin(angle))));
      if (q != clamp(q, ivec2(0), last)) continue;
      vec3 v;
      vec2 name;
      if (pixels < 8.0) {
        if (bare(q)) continue;
        v = placeAt(q) - p;
        name = texelFetch(faces, q, 0).zw;
      } else {
        vec4 told = texelFetch(thin, q / ${EACH}, 0);
        v = placeOf(min(q / ${EACH} * ${EACH} + ${EACH / 2}, last), dot(told.xy, vec2(256.0, 1.0)) * -255.0 / 4096.0) - p;
        name = told.zw;
      }
      float d2 = dot(v, v);
      float up = dot(v, n) / sqrt(d2 + 1e-9);
      float same = name == face.zw ? 0.14 : 0.0;
      float share = WAY * pow(t, WAY - 1.0);
      groove += share * max(0.0, 1.0 - d2 / (NEAR * NEAR)) * max(0.0, up - 0.12 - same);
      hollow += share * max(0.0, 1.0 - d2 / (far * far)) * max(0.0, up - 0.2 - same);
    }
    float open = 1.0 - (2.7 * groove * far / NEAR + 1.1 * hollow) / float(TAPS);

    float other = 0.0;
    float reach = line * metre;
    if (face.z + face.w > 0.0) {
      for (int i = 0; i < 12; i++) {
        float angle = turn + float(i) * 2.3999632;
        ivec2 q = here + ivec2(round(max(reach, 1.3) * sqrt((float(i) + 0.5) / 12.0) * vec2(cos(angle), sin(angle))));
        if (q != clamp(q, ivec2(0), last) || bare(q)) continue;
        vec2 name = texelFetch(faces, q, 0).zw;
        if (name.x + name.y > 0.0 && name != face.zw && abs(placeAt(q).z - p.z) < FLUSH) other += 1.0 / 12.0;
      }
    }
    float drawn = smoothstep(0.0, 0.5, other) * min(1.0, reach / 1.3);
    gl_FragColor = vec4(clamp(open, 0.0, 1.0), drawn, 0.0, 1.0);
  }
`;

const BLUR_FRAGMENT = `
  ${READ}
  uniform sampler2D picture;
  uniform ivec2 way;
  uniform float done;
  void main() {
    ivec2 here = ivec2(gl_FragCoord.xy);
    ivec2 last = ivec2(size) - 1;
    vec2 own = texelFetch(picture, here, 0).rg;
    if (!bare(here)) {
      vec3 p = placeAt(here);
      vec3 n = facingOf(texelFetch(faces, here, 0));
      vec2 sum = vec2(0.0);
      vec2 all = vec2(0.0);
      for (int i = -4; i <= 4; i++) {
        ivec2 q = here + i * way;
        if (q != clamp(q, ivec2(0), last) || bare(q)) continue;
        vec2 share = exp(-float(i * i) * vec2(0.1, line < 0.005 ? 0.9 : 0.1) - abs(dot(placeAt(q) - p, n)) * 400.0);
        sum += share * texelFetch(picture, q, 0).rg;
        all += share;
      }
      own = sum / all;
    }
    gl_FragColor = done > 0.5 ? vec4(pow(own.r, 1.6) * (1.0 - 0.5 * own.g), 0.0, 0.0, 1.0) : vec4(own, 0.0, 1.0);
  }
`;

const LINE = 0.0022;

export interface Occlusion {
  draw(scene: THREE.Scene, camera: THREE.PerspectiveCamera | THREE.OrthographicCamera, pane: THREE.Vector4, per: number): void; // prettier-ignore
  dispose(): void;
}

function fit(target: THREE.WebGLRenderTarget, width: number, height: number) {
  const room = (has: number, needs: number) => (needs <= has && has < needs + 8 ? has : needs);
  target.setSize(room(target.width, width), room(target.height, height));
  target.viewport.set(0, 0, width, height);
}

export function createOcclusion(renderer: THREE.WebGLRenderer, scene: THREE.Scene): Occlusion {
  const nearest = { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter } as const;
  const depthTexture = new THREE.DepthTexture(1, 1, THREE.UnsignedIntType);
  const faces = new THREE.WebGLRenderTarget(1, 1, { ...nearest, depthTexture });
  const picture = () => new THREE.WebGLRenderTarget(1, 1, { ...nearest, format: THREE.RGFormat, depthBuffer: false });
  const [first, second] = [picture(), picture()];
  const thin = new THREE.WebGLRenderTarget(1, 1, { ...nearest, depthBuffer: false });

  const drawn = { solid: { value: 1 }, cut: { value: 0 }, palette: { value: null as THREE.Texture | null } };
  const tells = new THREE.ShaderMaterial({
    ...{ uniforms: drawn, vertexShader: FACES_VERTEX, fragmentShader: FACES_FRAGMENT },
    blending: THREE.NoBlending,
  });
  tells.onBeforeRender = (_renderer, _scene, _camera, _geometry, object) => {
    const own = (object as unknown as THREE.Mesh).material as THREE.MeshStandardMaterial;
    tells.side = own.side;
    drawn.solid.value = +(own.depthWrite && own.colorWrite);
    drawn.cut.value = +(own.alphaTest > 0);
    drawn.palette.value = own.map;
    uniforms.line.value = object.userData.line ?? uniforms.line.value;
    tells.uniformsNeedUpdate = true;
  };

  const uniforms = {
    depths: { value: depthTexture },
    faces: { value: faces.texture },
    thin: { value: thin.texture },
    lens: shade.shadeLens,
    wide: { value: new THREE.Vector2() },
    deep: { value: true },
    size: shade.shadeSize,
    line: { value: LINE },
    picture: { value: null as THREE.Texture | null },
    way: { value: new THREE.Vector2() },
    done: { value: 0 },
  };
  const thins = everyPixel(uniforms, THIN_FRAGMENT);
  const look = everyPixel(uniforms, LOOK_FRAGMENT);
  const blur = everyPixel(uniforms, BLUR_FRAGMENT);
  const eye = new THREE.Camera();

  const figure = sample(tells);
  renderer.setRenderTarget(faces);
  tells.side = THREE.DoubleSide;
  renderer.compile(figure, eye, scene);
  tells.side = THREE.FrontSide;
  for (const thing of [figure, new THREE.Mesh(figure.geometry, tells)]) renderer.compile(thing, eye, scene);
  for (const [into, thing] of [
    [thin, thins],
    [first, look],
    [first, blur],
  ] as const) {
    renderer.setRenderTarget(into);
    renderer.compile(thing, eye);
  }
  renderer.setRenderTarget(null);

  return {
    draw(scene, camera, pane, per) {
      const { size, wide, deep } = uniforms;
      size.value.set(Math.ceil(pane.z / per), Math.ceil(pane.w / per));
      for (const target of [faces, first, second]) fit(target, size.value.x, size.value.y);
      fit(thin, Math.ceil(size.value.x / EACH), Math.ceil(size.value.y / EACH));
      const e = camera.projectionMatrix.elements;
      deep.value = e[15] === 0;
      shade.shadeLens.value.set(e[10], e[14], e[11], e[15]);
      wide.value.set(1 / e[0], 1 / e[5]);
      const pixel = (2 * wide.value.y) / size.value.y;
      shade.shadePixel.value.set(deep.value ? pixel : 0, deep.value ? 0 : pixel);
      shade.shadePane.value.set(pane.x, pane.y, size.value.x / pane.z, size.value.y / pane.w);

      const { mask } = camera.layers;
      uniforms.line.value = LINE;
      aside(renderer, scene, tells, () => {
        camera.layers.set(0);
        renderer.setRenderTarget(faces);
        renderer.render(scene, camera);
        camera.layers.mask = mask;
        renderer.setRenderTarget(thin);
        renderer.render(thins, eye);
        renderer.setRenderTarget(first);
        renderer.render(look, eye);
        for (const [from, to, x, y] of [
          [first, second, 1, 0],
          [second, first, 0, 1],
        ] as const) {
          uniforms.picture.value = from.texture;
          uniforms.way.value.set(x, y);
          uniforms.done.value = y;
          renderer.setRenderTarget(to);
          renderer.render(blur, eye);
        }
      });
      shade.shadePicture.value = first.texture;
      shade.shadeDepth.value = depthTexture;
      shade.shadeOn.value = 1;
    },
    dispose() {
      for (const target of [faces, thin, first, second]) target.dispose();
      for (const thing of [tells, thins, look, blur]) thing.dispose();
    },
  };
}
