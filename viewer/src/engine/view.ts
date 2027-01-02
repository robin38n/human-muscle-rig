import * as THREE from "three";
import { type Look, createBackdrop } from "./backdrop";
import { Glide } from "./glide";
import type { Vec3, ViewSpec } from "./meta";
import { FARTHEST, NEAREST } from "./navigate";
import { type Occlusion, type Shading, createOcclusion } from "./occlusion";
import { shade as figureShade } from "./occluded";
import type { Pane } from "./panes";
import { createRoom, prepareRoom } from "./props";
import { createScreen } from "./screen";
import { type Shade, createShade } from "./shade";
import { type Lens, type Side, type Sight, axesOf, distanceOf } from "./sight";

const DISTANCE = 6;
const FRAME = 1 / 60;
type Program = NonNullable<THREE.WebGLRenderer["info"]["programs"]>[number] & { isReady(): boolean };
const askUniformsAhead = (programs: Program[]) => {
  for (const program of programs) if (program.isReady()) program.getUniforms();
};
export const HOME: Side = { azimuth: Math.atan2(1, 3.5), elevation: Math.atan2(0.37, Math.hypot(1, 3.5)) };

export interface CameraState {
  type: "perspective" | "orthographic";
  position: Vec3;
  target: Vec3;
  fov?: number;
  height?: number;
}

export interface View {
  prepare(object: THREE.Object3D): Promise<unknown>;
  render(each?: (pane: number) => void): void;
  split(on: boolean): void;
  panes(): Pane[];
  paneAt(clientX: number, clientY: number): number;
  readonly sight: Sight;
  readonly shown: Sight;
  lens(): Lens;
  look(to: Partial<Sight>, seconds?: number): void;
  tick(now: number): void;
  arrive(): void;
  widen(span: number): void;
  setParallel(on: boolean): void;
  setView(spec: ViewSpec): void;
  resize(force?: boolean): void;
  setResized(resized: (before: Lens) => void): void;
  project(points: THREE.Vector3[], pane?: number): [number, number][];
  ray(clientX: number, clientY: number, pane?: number): THREE.Ray;
  pixel(clientX: number, clientY: number, pane?: number): { x: number; y: number; width: number; height: number };
  camera(): CameraState;
  cameraOf(sight: Sight): THREE.Camera;
  setCamera(state: CameraState): void;
  setLook(look: Look): void;
  stand(x: number, z: number): void;
  room(): THREE.Texture;
  expectRoom(): Promise<void>;
  setRestored(restored: () => void): void;
  readonly busy: boolean;
  dispose(): void;
  shotView(): ViewSpec;
  state: { camera: THREE.PerspectiveCamera | THREE.OrthographicCamera; dirty: boolean };
  renderer: THREE.WebGLRenderer;
}

export function createView(
  canvas: HTMLCanvasElement,
  scene: THREE.Scene,
  density: number,
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true }),
): View {
  renderer.setPixelRatio(density);
  const backdrop = createBackdrop(scene);

  const persp = new THREE.PerspectiveCamera(35, 1, 0.05, 50);
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 50);
  scene.add(persp, ortho);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f98, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 2.2);
  key.position.set(0.6, 1, 1.4);
  key.target.position.set(0, 0, -1);
  scene.add(key);

  let dirty = true;
  let shaded = false;
  const state: View["state"] = {
    camera: persp,
    get dirty() {
      return dirty;
    },
    set dirty(on) {
      dirty = on;
      if (on) shaded = false;
    },
  };
  let stands: [x: number, z: number] = [0, 0];
  let shade: Shade | null = createShade(renderer);
  function shadow() {
    if (!backdrop.shaded || state.camera.position.y < 0) return;
    const alone = panes().length === 1;
    if (shaded && alone) return;
    shade ??= createShade(renderer);
    backdrop.setShadow(shade.texture, shade.draw(scene, ...stands));
    shaded = alone;
  }

  let shading: Shading = "baked";
  let occlusion: Occlusion | null = createOcclusion(renderer, scene);
  const pane = new THREE.Vector4();
  function occlude() {
    figureShade.shadeOn.value = 0;
    if (shading === "baked") return;
    occlusion ??= createOcclusion(renderer, scene);
    const per = Math.max(1, Math.round(density)) * (shading === "coarse" ? 2 : 1);
    occlusion.draw(scene, state.camera, renderer.getCurrentViewport(pane), per);
  }
  const screen = createScreen(
    canvas,
    renderer,
    scene,
    () => state.camera,
    () => (shadow(), occlude()),
  );
  const { panes } = screen;

  const tan = () => Math.tan(THREE.MathUtils.degToRad(persp.fov / 2));
  const lens = (): Lens => {
    const [pane] = panes();
    return { tan: tan(), aspect: pane.width / pane.height, parallel: state.camera === ortho };
  };

  let goal: Sight = { target: new THREE.Vector3(0, 0.88, 0), ...HOME, span: 2.3 };
  let shown = goal;
  let glide: Glide | null = null;
  let begun: number | null = null;
  let at = 0;
  let least = 0;

  function use(camera: View["state"]["camera"]) {
    camera.add(key, key.target);
    state.camera = camera;
  }
  use(persp);

  function put() {
    const camera = state.camera;
    const span = Math.max(shown.span, least);
    place(camera, { ...shown, span });
    fit(span);
    camera.updateMatrixWorld();
    dirty = true;
  }

  function place(camera: View["state"]["camera"], sight: Sight) {
    const away = state.camera === persp ? distanceOf(sight, lens()) : DISTANCE;
    camera.position.copy(sight.target).addScaledVector(axesOf(sight).out, away);
    camera.rotation.set(-sight.elevation, sight.azimuth, 0, "YXZ");
  }

  function cameraOf(sight: Sight) {
    const deep = state.camera === persp;
    const camera = deep
      ? new THREE.PerspectiveCamera().copy(persp, false)
      : new THREE.OrthographicCamera().copy(ortho, false);
    place(camera, sight);
    if (!deep) camera.zoom = (2 * ortho.top) / sight.span;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    return camera;
  }

  function fit(span: number) {
    const [pane] = panes();
    persp.aspect = pane.width / pane.height;
    persp.updateProjectionMatrix();
    const a = panes().length > 1 ? persp.aspect : canvas.width / canvas.height;
    const half = span / 2;
    ortho.left = -half * a;
    ortho.right = half * a;
    ortho.top = half;
    ortho.bottom = -half;
    ortho.updateProjectionMatrix();
  }

  function look(to: Partial<Sight>, seconds = 0) {
    const before = glide?.before(at, goal) ?? null;
    goal = { ...goal, ...to };
    goal.span = THREE.MathUtils.clamp(goal.span, 2 * NEAREST * tan(), 2 * FARTHEST * tan());
    if (seconds > 0) [glide, begun, at] = [new Glide(shown, goal, seconds, before), null, 0];
    shown = glide ? glide.at(at, goal) : goal;
    put();
  }

  function cut(to: Sight, camera: View["state"]["camera"]) {
    [goal, shown, glide] = [to, to, null];
    use(camera);
    put();
  }

  function tick(now: number) {
    if (!glide) return;
    begun ??= now - FRAME;
    at = now - begun;
    shown = glide.at(at, goal);
    if (at >= glide.seconds) glide = null;
    put();
  }

  function arrive() {
    [shown, glide] = [goal, null];
    put();
  }

  function widen(span: number) {
    if (span === least) return;
    least = span;
    put();
  }

  let resized: ((before: Lens) => void) | null = null;
  function shaped(change: () => boolean) {
    const before = { ...lens(), aspect: persp.aspect };
    if (!change()) return;
    put();
    resized?.(before);
  }
  const resize = (force = false) => shaped(() => screen.resize(force));
  const split = (on: boolean) => shaped(() => (screen.split(on), true));

  function setParallel(on: boolean) {
    use(on ? ortho : persp);
    put();
  }

  function setView({ azimuth, elevation, center, height }: ViewSpec) {
    const side = { azimuth: THREE.MathUtils.degToRad(azimuth), elevation: THREE.MathUtils.degToRad(elevation) };
    cut({ target: new THREE.Vector3(...center), ...side, span: height }, ortho);
  }

  const gl = renderer.getContext() as WebGL2RenderingContext;
  let drawing: WebGLSync | null = null;
  function render(each?: (pane: number) => void) {
    screen.render(each);
    dirty = false;
    gl.deleteSync(drawing);
    drawing = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
  }

  function camera(): CameraState {
    const target = goal.target.toArray() as Vec3;
    const away = state.camera === persp ? distanceOf(goal, lens()) : DISTANCE;
    const position = goal.target.clone().addScaledVector(axesOf(goal).out, away).toArray() as Vec3;
    return state.camera === persp
      ? { type: "perspective", position, target, fov: persp.fov }
      : { type: "orthographic", position, target, height: goal.span };
  }

  function setCamera(s: CameraState) {
    const target = new THREE.Vector3(...s.target);
    const way = new THREE.Vector3(...s.position).sub(target);
    const away = way.length();
    const side = away > 0 ? { azimuth: Math.atan2(way.x, way.z), elevation: Math.asin(way.y / away) } : HOME;
    if (s.type === "orthographic") return cut({ target, ...side, span: s.height ?? 2 }, ortho);
    if (s.fov) persp.fov = s.fov;
    cut({ target, ...side, span: 2 * THREE.MathUtils.clamp(away, NEAREST, FARTHEST) * tan() }, persp);
  }

  function shotView(): ViewSpec {
    return {
      azimuth: THREE.MathUtils.radToDeg(Math.atan2(Math.sin(goal.azimuth), Math.cos(goal.azimuth))),
      elevation: THREE.MathUtils.radToDeg(goal.elevation),
      center: goal.target.toArray() as Vec3,
      height: goal.span,
    };
  }

  function stand(x: number, z: number) {
    stands = [x, z];
    backdrop.stand(x, z);
  }

  function setLook(look: Look) {
    backdrop.set(look);
    shading = look.shading;
    state.dirty = true;
  }

  let room: THREE.Texture | null = null;
  let restored: (() => void) | null = null;
  canvas.addEventListener("webglcontextrestored", () => {
    [room, shade, occlusion, drawing] = [null, null, null, null];
    restored?.();
    state.dirty = true;
  });
  async function prepare(object: THREE.Object3D) {
    await renderer.compileAsync(object, state.camera, scene);
    askUniformsAhead(renderer.info.programs as Program[]);
  }
  void prepare(scene);
  const sized = new ResizeObserver(() => resize());
  sized.observe(canvas);
  resize(true);
  return {
    prepare,
    render,
    split,
    panes,
    paneAt: screen.paneAt,
    get sight() {
      return goal;
    },
    get shown() {
      return shown;
    },
    lens,
    look,
    tick,
    arrive,
    widen,
    setParallel,
    setView,
    resize,
    setResized: (r) => (resized = r),
    project: screen.project,
    ray: screen.ray,
    pixel: screen.pixel,
    camera,
    cameraOf,
    setCamera,
    setLook,
    stand,
    room: () => (room ??= createRoom(renderer)),
    async expectRoom() {
      if (room) return;
      const letGo = await prepareRoom(renderer);
      room ??= createRoom(renderer);
      letGo();
    },
    setRestored: (r) => (restored = r),
    shotView,
    state,
    renderer,
    get busy() {
      return !!drawing && gl.getSyncParameter(drawing, gl.SYNC_STATUS) === gl.UNSIGNALED;
    },
    dispose() {
      sized.disconnect();
      room?.dispose();
      shade?.dispose();
      occlusion?.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
