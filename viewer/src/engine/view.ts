import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { BACKDROP_LAYER, type Look, createBackdrop } from "./backdrop";
import { GUIDE_LAYER } from "./mass";
import type { Vec3, ViewSpec } from "./meta";
import { FARTHEST, NEAREST } from "./navigate";
import { type Pane, paneAt as paneIn, panesOf } from "./panes";

/** Whether two views look at the same point from as far away, whatever the side. */
export function sameFraming(a: CameraState, b: CameraState): boolean {
  const target = (c: CameraState) => new THREE.Vector3(...c.target);
  const distance = (c: CameraState) => target(c).distanceTo(new THREE.Vector3(...c.position));
  return target(a).distanceTo(target(b)) < 1e-3 && Math.abs(distance(a) - distance(b)) < 1e-3;
}

const DISTANCE = 6; // metres; orthographic framing does not depend on it
const FIT_MARGIN = 1.05; // a figure that fits keeps this much room to the edge of its pane
const HOME = { position: new THREE.Vector3(1.0, 1.25, 3.5), target: new THREE.Vector3(0, 0.88, 0) };
const FRAME_MARGIN = 1.15; // a preset or a framing leaves this much room around the box, as reset does
const TURNS = 24; // sides a figure is looked at from for the room it takes
const POLE = 1e-3; // radians an orbit stays off straight up or down, where turning about the vertical is lost

/** The orbit camera as plain numbers, for the debug state. */
export interface CameraState {
  type: "perspective" | "orthographic";
  position: Vec3;
  target: Vec3;
  fov?: number;
  height?: number; // orthographic: metres the view shows from top to bottom
}

export interface View {
  /** Draw a frame; with two panes (`split`) `each` is told which one is drawn next, to show its figure. */
  render(each?: (pane: number) => void): void;
  /** One pane, or two halves that draw the same camera (the comparison). */
  split(on: boolean): void;
  /** The panes as laid out now. */
  panes(): Pane[];
  /** What a split view keeps whole: a pane changing its layout calls it (the figure with its equipment). */
  setBounds(bounds: () => THREE.Box3): void;
  /**
   * After a change of layout: move the camera back along its view direction, just far enough that the bounds fit a
   * pane; never closer. Only where they were whole before the change; a close-up stays.
   */
  fitBack(): void;
  /** The pane under a pointer position (client coordinates). */
  paneAt(clientX: number, clientY: number): number;
  setView(spec: ViewSpec): void;
  /** Back to the starting perspective view, framing `box` (the figure as posed) when given. */
  reset(box?: THREE.Box3): void;
  /** Size the drawing buffer to the canvas as laid out now. */
  resize(force?: boolean): void;
  /** Canvas pixel coordinates of world points, as drawn in a pane. */
  project(points: THREE.Vector3[], pane?: number): [number, number][];
  /** Ray from the camera through a pointer position (client coordinates) as the pane shows it. */
  ray(clientX: number, clientY: number, pane?: number): THREE.Ray;
  /** Pixel of a pointer position in a pane (the one under it unless given), and the pane's size. */
  pixel(clientX: number, clientY: number, pane?: number): { x: number; y: number; width: number; height: number };
  camera(): CameraState;
  setCamera(state: CameraState): void;
  /** Theme, floor and background of the picture. */
  setLook(look: Look): void;
  /** Lets the GPU go: the drawing ends with it. */
  dispose(): void;
  /** Take the camera round what it looks at: `left` and `up` in radians, as navigate.ts `CameraAction`. */
  orbit(left: number, up: number): void;
  /** Move the camera and what it looks at in the picture's plane, in metres. */
  pan(right: number, up: number): void;
  /** Metres a pixel of a pane spans at the depth the camera looks at. */
  perPixel(): number;
  /**
   * Come `factor` times closer (below 1: farther), within NEAREST and FARTHEST, towards the point under `at` (client
   * coordinates) where given. What the camera looks at stays within `within`, or comes no farther from it.
   */
  zoom(factor: number, at?: { x: number; y: number }, within?: THREE.Box3): void;
  /** Look at `box` from a direction (azimuth and elevation in degrees, as `setView`), just far enough that it fits. */
  look(from: { azimuth: number; elevation: number }, box: THREE.Box3): void;
  /** Fit `box` from the direction the camera looks from now. */
  frame(box: THREE.Box3): void;
  /**
   * Fit `points`, with `room` metres around each, from the direction the perspective camera looks from now, just far
   * enough that they stay in a pane when it turns round them.
   */
  surround(points: THREE.Vector3[], room: number): void;
  /** The current view as the camera of a verification shot (orthographic, by azimuth and elevation). */
  shotView(): ViewSpec;
  state: { camera: THREE.PerspectiveCamera | THREE.OrthographicCamera; dirty: boolean };
  renderer: THREE.WebGLRenderer;
  controls: OrbitControls;
}

// Owns renderer, cameras, lights and orbit controls. render() draws one frame synchronously. `density`: pixels drawn per
// CSS pixel.
export function createView(canvas: HTMLCanvasElement, scene: THREE.Scene, density = window.devicePixelRatio): View {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(density);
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
  controls.minDistance = NEAREST;
  controls.maxDistance = FARTHEST;
  // the stage's own wheel handling (engine/stage.ts) turns, pans and zooms; the controls keep dragging
  canvas.removeEventListener("wheel", (controls as unknown as { _onMouseWheel: EventListener })._onMouseWheel);
  controls.addEventListener("change", () => (state.dirty = true));

  persp.position.copy(HOME.position);
  controls.target.copy(HOME.target);
  controls.update();

  // Key light follows the camera so every side of the figure is lit.
  function attachLight(camera: THREE.Camera) {
    camera.add(key, key.target);
  }
  attachLight(persp);

  let splitOn = false;
  let bounds: (() => THREE.Box3) | null = null;
  const panes = () => panesOf(canvas.clientWidth || 1, canvas.clientHeight || 1, splitOn);
  const stacked = () => splitOn && panes()[1].y > 0;
  let wasStacked = false;
  let before = 1; // aspect of a pane before the last change of layout

  const size = new THREE.Vector2();
  function resize(force = false) {
    const w = canvas.clientWidth || 1,
      h = canvas.clientHeight || 1;
    if (!force && renderer.getSize(size).equals({ x: w, y: h })) return; // setting the size clears the canvas
    renderer.setSize(w, h, false);
    const old = persp.aspect;
    fit();
    if (stacked() !== wasStacked) {
      wasStacked = stacked();
      if (splitOn) {
        before = old;
        fitBack(); // the panes changed their shape: what was whole may be cut now
      }
    }
    state.dirty = true;
  }

  // The cameras take the aspect of a pane; the panes are alike.
  function fit() {
    const [pane] = panes();
    persp.aspect = pane.width / pane.height;
    persp.updateProjectionMatrix();
    fitOrtho();
  }

  function split(on: boolean) {
    before = persp.aspect;
    splitOn = on;
    wasStacked = stacked();
    fit();
    state.dirty = true;
  }

  // How far the bounds reach beyond a pane of this aspect at the camera as it is, with `margin` to spare: metres to
  // move back (perspective), or metres of height to add (orthographic). Zero or less: they lie inside.
  function overshoot(box: THREE.Box3, aspect: number, margin: number): number {
    const camera = state.camera;
    camera.updateMatrixWorld();
    const corner = new THREE.Vector3();
    const deep = camera instanceof THREE.PerspectiveCamera;
    const tan = deep ? Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) : 0.5; // orthographic: half the height is 0.5 of it
    const shown = deep ? 0 : camera.userData.height / camera.zoom;
    let most = -Infinity;
    for (let i = 0; i < 8; i++) {
      const { x, y, z } = corner
        .set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z)
        .applyMatrix4(camera.matrixWorldInverse);
      const reach = (margin * Math.max(Math.abs(x) / aspect, Math.abs(y))) / tan;
      most = Math.max(most, deep ? reach + z : reach - shown); // z = -depth
    }
    return most;
  }

  // Back off only if the bounds were whole in the panes before the last change of layout: a visitor who zoomed
  // into a detail has chosen to cut the figure, and keeps it.
  function fitBack() {
    const box = bounds?.();
    if (!box || box.isEmpty() || overshoot(box, before, 1) > 0) return;
    const more = overshoot(box, panes()[0].width / panes()[0].height, FIT_MARGIN);
    if (more <= 0) return;
    const camera = state.camera;
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.position.addScaledVector(camera.getWorldDirection(new THREE.Vector3()), -more);
      controls.update();
    } else {
      // an orthographic camera shows more by a larger height, not by distance
      const shown = camera.userData.height / camera.zoom;
      camera.zoom = camera.userData.height / (shown + more);
      camera.updateProjectionMatrix();
    }
    state.dirty = true;
  }

  function fitOrtho() {
    const h = ortho.userData.height,
      a = splitOn ? panes()[0].width / panes()[0].height : canvas.width / canvas.height;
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

  function render(each?: (pane: number) => void) {
    scene.updateMatrixWorld(true);
    state.camera.layers.enable(BACKDROP_LAYER); // floor and sky show in this pass only, the centre of mass's guide too
    state.camera.layers.enable(GUIDE_LAYER);
    if (splitOn) {
      const height = canvas.clientHeight;
      renderer.setScissorTest(true);
      panes().forEach((p, i) => {
        each?.(i);
        renderer.setViewport(p.x, height - p.y - p.height, p.width, p.height); // from the bottom left
        renderer.setScissor(p.x, height - p.y - p.height, p.width, p.height);
        renderer.render(scene, state.camera);
      });
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, canvas.clientWidth, height);
    } else {
      renderer.render(scene, state.camera);
    }
    state.camera.layers.disable(BACKDROP_LAYER);
    state.camera.layers.disable(GUIDE_LAYER);
    state.dirty = false;
  }

  function project(points: THREE.Vector3[], pane = 0): [number, number][] {
    const p = splitOn ? panes()[pane] : { x: 0, y: 0, width: canvas.clientWidth, height: canvas.clientHeight };
    state.camera.updateMatrixWorld();
    return points.map((point) => {
      const v = point.clone().project(state.camera);
      return [p.x + ((v.x + 1) / 2) * p.width, p.y + ((1 - v.y) / 2) * p.height];
    });
  }

  function paneAt(clientX: number, clientY: number): number {
    const r = canvas.getBoundingClientRect();
    return paneIn(panes(), clientX - r.left, clientY - r.top);
  }

  function pixel(clientX: number, clientY: number, pane?: number) {
    const r = canvas.getBoundingClientRect();
    if (!splitOn) return { x: clientX - r.left, y: clientY - r.top, width: r.width, height: r.height };
    const p = panes()[pane ?? paneAt(clientX, clientY)];
    return { x: clientX - r.left - p.x, y: clientY - r.top - p.y, width: p.width, height: p.height };
  }

  function ray(clientX: number, clientY: number, pane?: number): THREE.Ray {
    const { x, y, width, height } = pixel(clientX, clientY, pane);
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

  const _a = new THREE.Vector3(),
    _b = new THREE.Vector3();
  const _spherical = new THREE.Spherical();

  function orbit(left: number, up: number) {
    const camera = state.camera;
    _spherical.setFromVector3(_a.copy(camera.position).sub(controls.target));
    _spherical.theta -= left;
    const low = Math.max(POLE, controls.minPolarAngle),
      high = Math.min(Math.PI - POLE, controls.maxPolarAngle);
    _spherical.phi = THREE.MathUtils.clamp(_spherical.phi - up, low, high);
    camera.position.copy(controls.target).add(_a.setFromSpherical(_spherical));
    controls.update();
    state.dirty = true;
  }

  function pan(right: number, up: number) {
    const camera = state.camera;
    camera.updateMatrix();
    const by = _a.setFromMatrixColumn(camera.matrix, 0).multiplyScalar(right);
    by.addScaledVector(_b.setFromMatrixColumn(camera.matrix, 1), up);
    camera.position.add(by);
    controls.target.add(by);
    controls.update();
    state.dirty = true;
  }

  // The height a pane shows at the depth of the target, in metres.
  function shownHeight(): number {
    const c = state.camera;
    return c instanceof THREE.PerspectiveCamera
      ? 2 * c.position.distanceTo(controls.target) * Math.tan(THREE.MathUtils.degToRad(c.fov / 2))
      : c.userData.height / c.zoom;
  }

  function perPixel(): number {
    return shownHeight() / panes()[0].height;
  }

  function zoom(factor: number, at?: { x: number; y: number }, within?: THREE.Box3) {
    const camera = state.camera;
    const target = controls.target;
    const tan = Math.tan(THREE.MathUtils.degToRad(persp.fov / 2));
    const shown = shownHeight();
    // an orthographic view keeps the heights the perspective one shows at the nearest and farthest distance
    const next = THREE.MathUtils.clamp(shown / factor, 2 * NEAREST * tan, 2 * FARTHEST * tan);
    const f = shown / next;
    if (!Number.isFinite(f) || Math.abs(f - 1) < 1e-9) return;
    // the point under the pointer, on the plane through the target facing the camera, stays where it is
    const normal = camera.getWorldDirection(_a);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, target);
    const fixed = (at && ray(at.x, at.y).intersectPlane(plane, new THREE.Vector3())) || target.clone();
    const room = within?.clone().expandByPoint(target);
    const moved = target.clone().sub(fixed).divideScalar(f).add(fixed);
    if (camera instanceof THREE.PerspectiveCamera) camera.position.sub(fixed).divideScalar(f).add(fixed);
    else {
      camera.position.add(_b.copy(moved).sub(target));
      camera.zoom = camera.userData.height / next;
      camera.updateProjectionMatrix();
    }
    if (room) {
      const kept = room.clampPoint(moved, new THREE.Vector3());
      camera.position.add(_b.copy(kept).sub(moved));
      moved.copy(kept);
    }
    target.copy(moved);
    controls.update();
    state.dirty = true;
  }

  // The camera along `direction` (a unit vector from the box towards it) from the box's centre, just far enough that
  // the box fits a pane; an orthographic camera stays at its distance and shows the box's height instead.
  function lookAlong(direction: THREE.Vector3, box: THREE.Box3) {
    const camera = state.camera;
    const center = box.getCenter(new THREE.Vector3());
    const axes = new THREE.Matrix4().lookAt(direction, new THREE.Vector3(), camera.up);
    const right = new THREE.Vector3().setFromMatrixColumn(axes, 0),
      up = new THREE.Vector3().setFromMatrixColumn(axes, 1),
      back = new THREE.Vector3().setFromMatrixColumn(axes, 2);
    const aspect = panes()[0].width / panes()[0].height;
    const tan = Math.tan(THREE.MathUtils.degToRad(persp.fov / 2));
    let distance = 0,
      half = 0;
    for (let i = 0; i < 8; i++) {
      _a.set(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).sub(center);
      const reach = FRAME_MARGIN * Math.max(Math.abs(_a.dot(right)) / aspect, Math.abs(_a.dot(up)));
      distance = Math.max(distance, _a.dot(back) + reach / tan);
      half = Math.max(half, reach);
    }
    if (camera instanceof THREE.PerspectiveCamera) {
      distance = THREE.MathUtils.clamp(distance, NEAREST, FARTHEST);
      camera.position.copy(center).addScaledVector(direction, distance);
    } else {
      camera.position.copy(center).addScaledVector(direction, DISTANCE);
      camera.zoom = camera.userData.height / THREE.MathUtils.clamp(2 * half, 2 * NEAREST * tan, 2 * FARTHEST * tan);
      camera.updateProjectionMatrix();
    }
    controls.target.copy(center);
    controls.update();
    state.dirty = true;
  }

  function look({ azimuth, elevation }: { azimuth: number; elevation: number }, box: THREE.Box3) {
    const az = THREE.MathUtils.degToRad(azimuth),
      el = THREE.MathUtils.degToRad(elevation);
    lookAlong(new THREE.Vector3(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)), box);
  }

  function frame(box: THREE.Box3) {
    lookAlong(state.camera.position.clone().sub(controls.target).normalize(), box);
  }

  function surround(points: THREE.Vector3[], room: number) {
    const direction = persp.position.clone().sub(controls.target).normalize();
    const center = new THREE.Box3().setFromPoints(points).getCenter(new THREE.Vector3());
    const [sin, cos] = [direction.y, Math.hypot(direction.x, direction.z)];
    const tan = Math.tan(THREE.MathUtils.degToRad(persp.fov / 2));
    let distance = NEAREST;
    for (const point of points) {
      const { x, y, z } = _a.copy(point).sub(center);
      const radius = Math.hypot(x, z);
      for (let turn = 0; turn < TURNS; turn++) {
        const angle = (turn / TURNS) * 2 * Math.PI;
        const [side, near] = [Math.abs(radius * Math.sin(angle)), radius * Math.cos(angle)];
        const reach = Math.max((side + room) / persp.aspect, Math.abs(y * cos - near * sin) + room);
        distance = Math.max(distance, y * sin + near * cos + reach / tan);
      }
    }
    persp.position.copy(center).addScaledVector(direction, Math.min(distance, FARTHEST));
    controls.target.copy(center);
    use(persp);
    controls.update();
  }

  // a phone takes the GPU from a page in the background; three.js sets it up again, but nothing else asks for a frame
  canvas.addEventListener("webglcontextrestored", () => (state.dirty = true));
  const sized = new ResizeObserver(() => resize());
  sized.observe(canvas);
  resize(true);
  return {
    render,
    split,
    panes,
    setBounds: (b) => (bounds = b),
    fitBack,
    paneAt,
    setView,
    reset,
    resize,
    project,
    ray,
    pixel,
    camera,
    setCamera,
    setLook,
    orbit,
    pan,
    perPixel,
    zoom,
    look,
    frame,
    surround,
    shotView,
    state,
    renderer,
    controls,
    dispose() {
      sized.disconnect();
      controls.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
