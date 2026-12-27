// The shade on the figure, worked out for each picture: dark where surfaces meet, and a thin line between two structures
// that lie flush. The one baked into the model has a value for each vertex, a centimetre apart, and smears between them;
// this one has a value for each pixel, and is that of the pose shown and of what is shown of the figure.
//
// The figure is drawn once into a small picture of its own that tells of each pixel how far away it is, which way it faces
// and which structure it is. From these each pixel looks round itself for what stands out in front of its surface, after
// McGuire, Mara and Luebke, "Scalable Ambient Obscurance" (2012). The materials read the result (occluded.ts).
import * as THREE from "three";
import { aside, everyPixel } from "./aside";
import { METRES, shade } from "./occluded";
import { sample } from "./model";

/**
 * How the figure is shaded: worked out for the picture, a value for each CSS pixel or for four of them, or as baked into
 * the model. Each asks less of the graphics card than the one before it (pace.ts).
 */
export const SHADINGS = ["fine", "coarse", "baked"] as const;
export type Shading = (typeof SHADINGS)[number];

const FACES_VERTEX = /* glsl */ `
  #include <common>
  #include <skinning_pars_vertex>
  attribute vec2 structure;
  varying vec3 facing;
  varying float across; // the palette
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

// the way a surface faces in two numbers: the sphere folded onto an octahedron and that laid flat
const FACES_FRAGMENT = /* glsl */ `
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

const READ = /* glsl */ `
  uniform highp sampler2D depths;
  uniform sampler2D faces;
  uniform vec4 lens;
  uniform vec2 wide; // metres the picture shows to either side and up: with perspective (deep) by metre of depth
  uniform bool deep;
  uniform vec2 size;
  uniform float line; // metres from another structure that lies flush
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

const EACH = 4; // pixels each way of which the thinned picture has one

// Far from a place the taps would read all over the memory of the graphics card, which takes a small one most of its time.
// They read this picture, a sixteenth as large: the depth in the first two numbers, in steps of a quarter of a millimetre,
// and the structure in the others.
const THIN_FRAGMENT = /* glsl */ `
  ${READ}
  void main() {
    ivec2 p = min(ivec2(gl_FragCoord.xy) * ${EACH} + ${EACH / 2}, ivec2(size) - 1);
    float d = bare(p) ? 65535.0 : floor(min(-placeAt(p).z * 4096.0, 65534.0));
    gl_FragColor = vec4(floor(d / 256.0) / 255.0, mod(d, 256.0) / 255.0, texelFetch(faces, p, 0).zw);
  }
`;

const LOOK_FRAGMENT = /* glsl */ `
  ${READ}
  uniform sampler2D thin;
  const int TAPS = 16; // with the blur within a third of one step in 255 of what 400 find
  const float NEAR = 0.026; // metres round a place within which what stands out darkens it: a groove between two muscles,
  const float FAR = 0.09; // and a hollow, such as an armpit
  const float WAY = 1.6; // by which the taps lie closer together near the place
  const float FLUSH = 0.008; // metres another structure may be nearer or farther away and lie flush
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
    float metre = 0.5 * size.y / (wide.y * (deep ? -p.z : 1.0)); // in pixels, here
    float far = min(FAR, 0.3 * size.y / metre); // close up it would reach over the whole picture
    // another turn of the spiral for each pixel, which the blur evens out again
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
      // the dents of one muscle, of flat faces that its normals smooth over, are no grooves
      float same = name == face.zw ? 0.14 : 0.0;
      float share = WAY * pow(t, WAY - 1.0); // each tap stands for the taps there would be, evenly spread
      groove += share * max(0.0, 1.0 - d2 / (NEAR * NEAR)) * max(0.0, up - 0.12 - same);
      hollow += share * max(0.0, 1.0 - d2 / (far * far)) * max(0.0, up - 0.2 - same);
    }
    float open = 1.0 - (2.7 * groove * far / NEAR + 1.1 * hollow) / float(TAPS);

    // the line: how much of what lies closest is another structure, itself no bone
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
    // never thinner than a pixel but fainter instead, as the lines of the grid
    float drawn = smoothstep(0.0, 0.5, other) * min(1.0, reach / 1.3);
    gl_FragColor = vec4(clamp(open, 0.0, 1.0), drawn, 0.0, 1.0);
  }
`;

// evens out the turns of the spirals along one way, over what lies in the plane of the place
const BLUR_FRAGMENT = /* glsl */ `
  ${READ}
  uniform sampler2D picture;
  uniform ivec2 way;
  uniform float done; // 1 the second time, which leaves the shade itself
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
        // a fine line is evened out over its neighbours alone, or it would be no fine one
        vec2 share = exp(-float(i * i) * vec2(0.1, line < 0.005 ? 0.9 : 0.1) - abs(dot(placeAt(q) - p, n)) * 400.0);
        sum += share * texelFetch(picture, q, 0).rg;
        all += share;
      }
      own = sum / all;
    }
    gl_FragColor = done > 0.5 ? vec4(pow(own.r, 1.6) * (1.0 - 0.5 * own.g), 0.0, 0.0, 1.0) : vec4(own, 0.0, 1.0);
  }
`;

/**
 * Metres to either side over which a line between two structures darkens them, where a mesh asks for no other
 * (`userData.line`).
 */
const LINE = 0.0022;

export interface Occlusion {
  /**
   * Work out the shade of what is on in the scene for the pane that is drawn next, `pane` in pixels of the canvas (its
   * corner, width and height), a value for `per` of them each way.
   */
  draw(scene: THREE.Scene, camera: THREE.PerspectiveCamera | THREE.OrthographicCamera, pane: THREE.Vector4, per: number): void; // prettier-ignore
  dispose(): void;
}

// A pane's picture goes into a target of its size or a little larger: the two halves of an odd width differ by a pixel, and
// a target of another size is made anew.
function fit(target: THREE.WebGLRenderTarget, width: number, height: number) {
  const room = (has: number, needs: number) => (needs <= has && has < needs + 8 ? has : needs);
  target.setSize(room(target.width, width), room(target.height, height));
  target.viewport.set(0, 0, width, height);
}

/** Its programs are made from here on, while the page goes on, for what stands in the scene and its lights. */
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
  // what an object is drawn with on the canvas says whether it hides what is behind it, and which cells are cut out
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

  // a program is made for what it draws into, for the lights about, though it takes none, and for the sides it draws
  const figure = sample(tells);
  renderer.setRenderTarget(faces);
  tells.side = THREE.DoubleSide; // the lighter model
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
        camera.layers.set(0); // the figure and its equipment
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
