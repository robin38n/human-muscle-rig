import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { BACKDROP_LAYER, type Look, createBackdrop } from "./backdrop";
import type { Vec3, ViewSpec } from "./meta";

const DISTANCE = 6; // metres; orthographic framing does not depend on it
const HOME = { position: new THREE.Vector3(1.0, 1.25, 3.5), target: new THREE.Vector3(0, 0.88, 0) };

/** The orbit camera as plain numbers, for the debug state. */
export interface CameraState {
  type: "perspective" | "orthographic";
  position: Vec3;
  target: Vec3;
  fov?: number;
  height?: number; // orthographic: metres the view shows from top to bottom
}

export interface View {
  render(): void;
  setView(spec: ViewSpec): void;
  /** Back to the starting perspective view, framing `box` (the figure as posed) when given. */
  reset(box?: THREE.Box3): void;
  /** Size the drawing buffer to the canvas as laid out now. */
  resize(force?: boolean): void;
  /** Canvas pixel coordinates of world points. */
  project(points: THREE.Vector3[]): [number, number][];
  /** Ray from the camera through a pointer position (client coordinates). */
  ray(clientX: number, clientY: number): THREE.Ray;
  /** Canvas pixel of a pointer position, and the canvas size. */
  pixel(clientX: number, clientY: number): { x: number; y: number; width: number; height: number };
  camera(): CameraState;
  setCamera(state: CameraState): void;
  /** Theme, floor and background of the picture. */
  setLook(look: Look): void;
  /** The current view as the camera of a verification shot (orthographic, by azimuth and elevation). */
  shotView(): ViewSpec;
  state: { camera: THREE.PerspectiveCamera | THREE.OrthographicCamera; dirty: boolean };
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
}

// Owns renderer, cameras, lights and orbit controls. render() draws one frame synchronously.
export function createView(canvas: HTMLCanvasElement, scene: THREE.Scene): View {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  const backdrop = createBackdrop(scene);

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

  persp.position.copy(HOME.position);
  controls.target.copy(HOME.target);
  controls.update();

  // Key light follows the camera so every side of the figure is lit.
  function attachLight(camera: THREE.Camera) {
    camera.add(key, key.target);
  }
  attachLight(persp);

  const size = new THREE.Vector2();
  function resize(force = false) {
    const w = canvas.clientWidth || 1,
      h = canvas.clientHeight || 1;
    if (!force && renderer.getSize(size).equals({ x: w, y: h })) return; // setting the size clears the canvas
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

  function use(camera: THREE.PerspectiveCamera | THREE.OrthographicCamera) {
    attachLight(camera);
    controls.object = camera;
    state.camera = camera;
    state.dirty = true;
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

  function reset(box?: THREE.Box3) {
    const target = box ? box.getCenter(new THREE.Vector3()) : HOME.target.clone();
    const direction = HOME.position.clone().sub(HOME.target);
    if (box) {
      // far enough that the box fits the view vertically and horizontally
      const size = box.getSize(new THREE.Vector3());
      const fit = Math.max(size.y, Math.max(size.x, size.z) / persp.aspect) * 1.15;
      direction.setLength(fit / 2 / Math.tan(THREE.MathUtils.degToRad(persp.fov / 2)) + Math.max(size.x, size.z) / 2);
    }
    persp.position.copy(target).add(direction);
    controls.target.copy(target);
    use(persp);
    controls.update();
  }

  function render() {
    scene.updateMatrixWorld(true);
    state.camera.layers.enable(BACKDROP_LAYER); // floor and sky show in this pass only
    renderer.render(scene, state.camera);
    state.camera.layers.disable(BACKDROP_LAYER);
    state.dirty = false;
  }

  function project(points: THREE.Vector3[]): [number, number][] {
    const w = canvas.clientWidth,
      h = canvas.clientHeight;
    state.camera.updateMatrixWorld();
    return points.map((p) => {
      const v = p.clone().project(state.camera);
      return [((v.x + 1) / 2) * w, ((1 - v.y) / 2) * h];
    });
  }

  function pixel(clientX: number, clientY: number) {
    const r = canvas.getBoundingClientRect();
    return { x: clientX - r.left, y: clientY - r.top, width: r.width, height: r.height };
  }

  function ray(clientX: number, clientY: number): THREE.Ray {
    const { x, y, width, height } = pixel(clientX, clientY);
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(new THREE.Vector2((x / width) * 2 - 1, 1 - (y / height) * 2), state.camera);
    return raycaster.ray;
  }

  function camera(): CameraState {
    const c = state.camera;
    const base = { position: c.position.toArray() as Vec3, target: controls.target.toArray() as Vec3 };
    return c instanceof THREE.PerspectiveCamera
      ? { type: "perspective", ...base, fov: c.fov }
      : { type: "orthographic", ...base, height: c.userData.height / c.zoom };
  }

  function setCamera(s: CameraState) {
    if (s.type === "orthographic") {
      const d = new THREE.Vector3(...s.position).sub(new THREE.Vector3(...s.target));
      setView({
        azimuth: THREE.MathUtils.radToDeg(Math.atan2(d.x, d.z)),
        elevation: THREE.MathUtils.radToDeg(Math.asin(d.y / d.length())),
        center: s.target,
        height: s.height ?? 2,
      });
      return;
    }
    persp.position.set(...s.position);
    if (s.fov) persp.fov = s.fov;
    persp.updateProjectionMatrix();
    controls.target.set(...s.target);
    use(persp);
    controls.update();
  }

  function setLook(look: Look) {
    backdrop.set(look);
    state.dirty = true;
  }

  function shotView(): ViewSpec {
    const c = state.camera;
    const d = c.position.clone().sub(controls.target);
    const height =
      c instanceof THREE.PerspectiveCamera
        ? 2 * d.length() * Math.tan(THREE.MathUtils.degToRad(c.fov / 2))
        : c.userData.height / c.zoom;
    return {
      azimuth: THREE.MathUtils.radToDeg(Math.atan2(d.x, d.z)),
      elevation: THREE.MathUtils.radToDeg(Math.asin(d.y / d.length())),
      center: controls.target.toArray() as Vec3,
      height,
    };
  }

  new ResizeObserver(() => resize()).observe(canvas);
  resize(true);
  return {
    render,
    setView,
    reset,
    resize,
    project,
    ray,
    pixel,
    camera,
    setCamera,
    setLook,
    shotView,
    state,
    renderer,
    controls,
  };
}
