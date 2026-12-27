import * as THREE from "three";
import { BACKDROP_LAYER } from "./backdrop";
import { GUIDE_LAYER } from "./mass";
import { type Pane, paneAt as paneIn, panesOf } from "./panes";

/** What is drawn on the canvas, whole or in two panes that share the one `camera`, and what lies where on it. */
export function createScreen(
  canvas: HTMLCanvasElement,
  renderer: THREE.WebGLRenderer,
  scene: THREE.Scene,
  camera: () => THREE.Camera,
  before: () => void, // what is drawn aside for a pane before it, with its figure on and its place on the canvas set
) {
  let halved = false;
  const panes = (): Pane[] => panesOf(canvas.clientWidth || 1, canvas.clientHeight || 1, halved);

  const size = new THREE.Vector2();
  // Sizes the drawing buffer to the canvas as laid out now; whether it had another size.
  function resize(force: boolean): boolean {
    const w = canvas.clientWidth || 1,
      h = canvas.clientHeight || 1;
    if (!force && renderer.getSize(size).equals({ x: w, y: h })) return false; // setting the size clears the canvas
    renderer.setSize(w, h, false);
    return true;
  }

  function render(each?: (pane: number) => void) {
    scene.updateMatrixWorld(true);
    camera().layers.enable(BACKDROP_LAYER); // floor and sky show in this pass only, the centre of mass's guide too
    camera().layers.enable(GUIDE_LAYER);
    if (halved) {
      const height = canvas.clientHeight;
      renderer.setScissorTest(true);
      panes().forEach((p, i) => {
        each?.(i);
        renderer.setViewport(p.x, height - p.y - p.height, p.width, p.height); // from the bottom left
        renderer.setScissor(p.x, height - p.y - p.height, p.width, p.height);
        before();
        renderer.render(scene, camera());
      });
      renderer.setScissorTest(false);
      renderer.setViewport(0, 0, canvas.clientWidth, height);
    } else {
      before();
      renderer.render(scene, camera());
    }
    camera().layers.disable(BACKDROP_LAYER);
    camera().layers.disable(GUIDE_LAYER);
  }

  function project(points: THREE.Vector3[], pane = 0): [number, number][] {
    const p = panes()[pane];
    camera().updateMatrixWorld();
    return points.map((point) => {
      const v = point.clone().project(camera());
      return [p.x + ((v.x + 1) / 2) * p.width, p.y + ((1 - v.y) / 2) * p.height];
    });
  }

  function paneAt(clientX: number, clientY: number): number {
    const r = canvas.getBoundingClientRect();
    return paneIn(panes(), clientX - r.left, clientY - r.top);
  }

  function pixel(clientX: number, clientY: number, pane?: number) {
    const r = canvas.getBoundingClientRect();
    if (!halved) return { x: clientX - r.left, y: clientY - r.top, width: r.width, height: r.height };
    const p = panes()[pane ?? paneAt(clientX, clientY)];
    return { x: clientX - r.left - p.x, y: clientY - r.top - p.y, width: p.width, height: p.height };
  }

  function ray(clientX: number, clientY: number, pane?: number): THREE.Ray {
    const { x, y, width, height } = pixel(clientX, clientY, pane);
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(new THREE.Vector2((x / width) * 2 - 1, 1 - (y / height) * 2), camera());
    return raycaster.ray;
  }

  return { panes, split: (on: boolean) => void (halved = on), resize, render, project, paneAt, pixel, ray };
}
