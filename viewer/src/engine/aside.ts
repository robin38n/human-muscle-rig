// Pictures that are drawn beside the canvas, for what the canvas shows to be worked out from them: the shadow on the floor
// (shade.ts) and the shade on the figure (occlusion.ts).
import * as THREE from "three";

export const fullTriangle = () =>
  new THREE.BufferGeometry().setAttribute(
    "position",
    new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3),
  );

/**
 * What `draw` draws into targets of its own, the scene in one material and before nothing; the scene and the renderer are
 * then as they were.
 */
export function aside(renderer: THREE.WebGLRenderer, scene: THREE.Scene, material: THREE.Material, draw: () => void) {
  const { background, overrideMaterial } = scene;
  const alpha = renderer.getClearAlpha();
  const clear = new THREE.Color();
  renderer.getClearColor(clear);
  try {
    [scene.background, scene.overrideMaterial] = [null, material];
    renderer.setClearColor(0x000000, 0);
    draw();
  } finally {
    renderer.setRenderTarget(null);
    renderer.setClearColor(clear, alpha);
    Object.assign(scene, { background, overrideMaterial });
  }
}

const PIXEL_VERTEX = /* glsl */ `
  varying vec2 at;
  void main() {
    at = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

/** A scene that works out every pixel of what it is drawn into; `at` tells the fragment shader where that lies, 0 to 1. */
export function everyPixel(uniforms: Record<string, THREE.IUniform>, fragmentShader: string) {
  const mesh = new THREE.Mesh(
    fullTriangle(),
    new THREE.ShaderMaterial({
      ...{ uniforms, vertexShader: PIXEL_VERTEX, fragmentShader },
      ...{ depthTest: false, depthWrite: false, blending: THREE.NoBlending },
    }),
  );
  mesh.frustumCulled = false;
  mesh.layers.enableAll(); // whatever the camera sees
  const dispose = () => (mesh.geometry.dispose(), mesh.material.dispose());
  return Object.assign(new THREE.Scene().add(mesh), { dispose });
}
