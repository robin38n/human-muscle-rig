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

const DISTANCE = 6; // metres; orthographic framing does not depend on it
const FRAME = 1 / 60; // seconds a glide is under way in the first frame that shows it
// three.js's types leave out that a program tells whether it is made
type Program = NonNullable<THREE.WebGLRenderer["info"]["programs"]>[number] & { isReady(): boolean };
/** The side the viewer starts from: the front left, a little from above. */
export const HOME: Side = { azimuth: Math.atan2(1, 3.5), elevation: Math.atan2(0.37, Math.hypot(1, 3.5)) };

/** The camera as plain numbers, for the debug state. */
export interface CameraState {
  type: "perspective" | "orthographic";
  position: Vec3;
  target: Vec3;
  fov?: number;
  height?: number; // orthographic: metres the view shows from top to bottom
}

export interface View {
  /**
   * Have the graphics card make the programs an object is drawn with, while the page goes on: one that is made as it is
   * first drawn with stops the page for a tenth of a second or more at a first visit.
   */
  prepare(object: THREE.Object3D): Promise<unknown>;
  /** Draw a frame; with two panes (`split`) `each` is told which one is drawn next, to show its figure. */
  render(each?: (pane: number) => void): void;
  /** One pane, or two halves that draw the same camera (the comparison). */
  split(on: boolean): void;
  /** The panes as laid out now. */
  panes(): Pane[];
  /** The pane under a pointer position (client coordinates). */
  paneAt(clientX: number, clientY: number): number;
  /** The sight the view goes to, which is the one it shows while no glide is under way. */
  readonly sight: Sight;
  /** The sight it shows now. */
  readonly shown: Sight;
  /** What a pane is seen through. */
  lens(): Lens;
  /**
   * Another sight, or some parts of one. Over `seconds` the view glides there from what it shows; without, it is there
   * at once, and a glide under way goes along with the change.
   */
  look(to: Partial<Sight>, seconds?: number): void;
  /** One frame on along a glide, if one is under way, at `now` in seconds. */
  tick(now: number): void;
  /** A glide under way ends at once, where it goes. */
  arrive(): void;
  /** Show at least `span` metres from top to bottom, whatever the sight, until told otherwise; 0 for no more than it. */
  widen(span: number): void;
  /** Seen in perspective, or without it (`parallel`), as large at the depth looked at. */
  setParallel(on: boolean): void;
  /** The camera of a verification shot, at once. */
  setView(spec: ViewSpec): void;
  /** Size the drawing buffer to the canvas as laid out now. */
  resize(force?: boolean): void;
  /** Called when the canvas or its panes have another shape than what they were seen through `before`. */
  setResized(resized: (before: Lens) => void): void;
  /** Canvas pixel coordinates of world points, as drawn in a pane. */
  project(points: THREE.Vector3[], pane?: number): [number, number][];
  /** Ray from the camera through a pointer position (client coordinates) as the pane shows it. */
  ray(clientX: number, clientY: number, pane?: number): THREE.Ray;
  /** Pixel of a pointer position in a pane (the one under it unless given), and the pane's size. */
  pixel(clientX: number, clientY: number, pane?: number): { x: number; y: number; width: number; height: number };
  /** The camera of the sight the view goes to. */
  camera(): CameraState;
  /** A camera of its own for another sight, seen through the same lens. */
  cameraOf(sight: Sight): THREE.Camera;
  /** The camera of a state, at once. */
  setCamera(state: CameraState): void;
  /** Theme, floor and background of the picture. */
  setLook(look: Look): void;
  /** Where the figure stands on the floor, which is lit and shaded round it. */
  stand(x: number, z: number): void;
  /** What the metal of the equipment reflects, made when first asked for. */
  room(): THREE.Texture;
  /** The same made ahead, while the page goes on. */
  expectRoom(): Promise<void>;
  /** Called when the GPU was taken away and is back: the `room` is another one then. */
  setRestored(restored: () => void): void;
  /** Whether the graphics card is still at the picture drawn last. */
  readonly busy: boolean;
  /** Lets the GPU go: the drawing ends with it. */
  dispose(): void;
  /** The sight the view goes to, as the camera of a verification shot (orthographic, by azimuth and elevation). */
  shotView(): ViewSpec;
  /** `dirty`: set by whatever changes what stands on the stage, whose shadow is then drawn anew with it. */
  state: { camera: THREE.PerspectiveCamera | THREE.OrthographicCamera; dirty: boolean };
  renderer: THREE.WebGLRenderer;
}

// Owns renderer, cameras and lights, and puts the camera where a sight says. render() draws one frame synchronously.
// `density`: pixels drawn per CSS pixel; `renderer`: another one than the canvas's own, for a test without a GPU.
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
  let shaded = false; // the shadow on the floor is that of what stands there now
  const state: View["state"] = {
    camera: persp,
    get dirty() {
      return dirty;
    },
    set dirty(on) {
      dirty = on;
      if (on) shaded = false; // the view's own moves set `dirty` past this: they leave the shadow as it is
    },
  };
  let stands: [x: number, z: number] = [0, 0]; // the figure, on the floor
  let shade: Shade | null = createShade(renderer);
  function shadow() {
    if (!backdrop.shaded || state.camera.position.y < 0) return; // seen from below the floor is not there
    const alone = panes().length === 1; // each of two panes has a figure of its own
    if (shaded && alone) return;
    shade ??= createShade(renderer);
    backdrop.setShadow(shade.texture, shade.draw(scene, ...stands));
    shaded = alone;
  }

  let shading: Shading = "baked";
  let occlusion: Occlusion | null = createOcclusion(renderer, scene);
  const pane = new THREE.Vector4();
  // the shade on what the pane drawn next shows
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
    const [pane] = panes(); // the panes are alike
    return { tan: tan(), aspect: pane.width / pane.height, parallel: state.camera === ortho };
  };

  let goal: Sight = { target: new THREE.Vector3(0, 0.88, 0), ...HOME, span: 2.3 };
  let shown = goal;
  let glide: Glide | null = null;
  let begun: number | null = null; // when the glide's first frame was drawn, null before it
  let at = 0; // seconds of it shown
  let least = 0; // metres shown from top to bottom, whatever the sight

  // The key light follows the camera, so every side of the figure is lit.
  function use(camera: View["state"]["camera"]) {
    camera.add(key, key.target);
    state.camera = camera;
  }
  use(persp);

  // The camera where the sight shown says.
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
    const camera = deep // without the light that goes along with it
      ? new THREE.PerspectiveCamera().copy(persp, false)
      : new THREE.OrthographicCamera().copy(ortho, false);
    place(camera, sight);
    if (!deep) camera.zoom = (2 * ortho.top) / sight.span;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    return camera;
  }

  // The cameras' pictures in the shape of a pane.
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

  // A sight at once, whatever glide is under way.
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
  // The cameras in the shape the panes have now; `change` whether they were given another one.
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

  // azimuth 0 = camera on +Z looking toward the figure's front; 90 = camera on +X.
  function setView({ azimuth, elevation, center, height }: ViewSpec) {
    const side = { azimuth: THREE.MathUtils.degToRad(azimuth), elevation: THREE.MathUtils.degToRad(elevation) };
    cut({ target: new THREE.Vector3(...center), ...side, span: height }, ortho);
  }

  const gl = renderer.getContext() as WebGL2RenderingContext;
  let drawing: WebGLSync | null = null; // passed by the graphics card once it has the picture drawn last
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
    const side = { azimuth: Math.atan2(way.x, way.z), elevation: Math.asin(way.y / away) };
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
  // a phone takes the GPU from a page in the background; three.js sets it up again, but not what was drawn there, and
  // nothing else asks for a frame
  canvas.addEventListener("webglcontextrestored", () => {
    [room, shade, occlusion, drawing] = [null, null, null, null];
    restored?.();
    state.dirty = true;
  });
  async function prepare(object: THREE.Object3D) {
    await renderer.compileAsync(object, state.camera, scene);
    // the first use of a program waits for the graphics card to tell its uniforms: asked for ahead too
    for (const program of renderer.info.programs as Program[]) if (program.isReady()) program.getUniforms();
  }
  void prepare(scene); // the backdrop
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
