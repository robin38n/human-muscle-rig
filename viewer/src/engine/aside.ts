import * as THREE from "three";

export const fullTriangle = () =>
  new THREE.BufferGeometry().setAttribute(
    "position",
    new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3),
  );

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

const PIXEL_VERTEX = `
  varying vec2 at;
  void main() {
    at = position.xy * 0.5 + 0.5;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

export function everyPixel(uniforms: Record<string, THREE.IUniform>, fragmentShader: string) {
  const mesh = new THREE.Mesh(
    fullTriangle(),
    new THREE.ShaderMaterial({
      ...{ uniforms, vertexShader: PIXEL_VERTEX, fragmentShader },
      ...{ depthTest: false, depthWrite: false, blending: THREE.NoBlending },
    }),
  );
  mesh.frustumCulled = false;
  mesh.layers.enableAll();
  const dispose = () => (mesh.geometry.dispose(), mesh.material.dispose());
  return Object.assign(new THREE.Scene().add(mesh), { dispose });
}
