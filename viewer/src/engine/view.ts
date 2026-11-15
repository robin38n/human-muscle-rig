import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import type { ViewSpec } from "./meta";

const DISTANCE = 6; // metres; orthographic framing does not depend on it

export interface View {
  render(): void;
  setView(spec: ViewSpec): void;
  state: { camera: THREE.Camera; dirty: boolean };
  renderer: THREE.WebGLRenderer;
}

// Owns renderer, cameras, lights and orbit controls. render() draws one frame synchronously.
export function createView(canvas: HTMLCanvasElement, scene: THREE.Scene): View {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  scene.background = new THREE.Color(0xe9ebee);

  const persp = new THREE.PerspectiveCamera(35, 1, 0.05, 50);
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 50);
  ortho.userData.height = 1;
  scene.add(persp, ortho);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f98, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(0.6, 1, 1.4);
  key.target.position.set(0, 0, -1);
  scene.add(key);

  const state: View["state"] = { camera: persp, dirty: true };
  const controls = new OrbitControls<THREE.Camera>(persp, canvas);
  controls.enableDamping = false;
  controls.addEventListener("change", () => (state.dirty = true));

  persp.position.set(1.0, 1.25, 3.5);
  controls.target.set(0, 0.88, 0);
  controls.update();

  // Key light follows the camera so every side of the figure is lit.
  function attachLight(camera: THREE.Camera) {
    camera.add(key, key.target);
  }
  attachLight(persp);

  function resize() {
    const w = window.innerWidth,
      h = window.innerHeight;
    renderer.setSize(w, h, false);
    persp.aspect = w / h;
    persp.updateProjectionMatrix();
    fitOrtho();
    state.dirty = true;
  }

  function fitOrtho() {
    const h = ortho.userData.height,
      a = canvas.width / canvas.height;
    ortho.left = (-h * a) / 2;
    ortho.right = (h * a) / 2;
    ortho.top = h / 2;
    ortho.bottom = -h / 2;
    ortho.updateProjectionMatrix();
  }

  // azimuth 0 = camera on +Z looking toward the figure's front; 90 = camera on +X.
  function setView({ azimuth, elevation, center, height }: ViewSpec) {
    const az = THREE.MathUtils.degToRad(azimuth),
      el = THREE.MathUtils.degToRad(elevation);
    const target = new THREE.Vector3(...center);
    ortho.userData.height = height;
    ortho.zoom = 1;
    ortho.position.set(
      target.x + DISTANCE * Math.sin(az) * Math.cos(el),
      target.y + DISTANCE * Math.sin(el),
      target.z + DISTANCE * Math.cos(az) * Math.cos(el),
    );
    ortho.up.set(0, 1, 0);
    ortho.lookAt(target);
    attachLight(ortho);
    fitOrtho();
    controls.object = ortho;
    controls.target.copy(target);
    controls.update();
    state.camera = ortho;
    state.dirty = true;
  }

  function render() {
    scene.updateMatrixWorld(true);
    renderer.render(scene, state.camera);
    state.dirty = false;
  }

  window.addEventListener("resize", resize);
  resize();
  return { render, setView, state, renderer };
}
