// What lies under the pointer: the palette cell (GPU, one pixel) and, for debug marks, the surface point. And how much is
// seen of some cells from one side or another, in small pictures.
import * as THREE from "three";
import type { Meta, Vec3 } from "./meta";
import { type Model, layersIn } from "./model";

export interface Picker {
  /** Have the graphics card make its programs (`View.prepare`). */
  prepare(): Promise<unknown>;
  /** Copy the cut-out (alpha) of the display palette, so hidden cells cannot be picked. */
  sync(palette: THREE.DataTexture): void;
  /**
   * Palette cell drawn at canvas pixel (x, y), or null for the background. With `throughCutouts` the cells the
   * display palette cuts out (soft tissue in X-ray) count as solid, as in the normal view.
   */
  cell(...at: Asked): number | null;
  /** The same as soon as the graphics card has it, while the page goes on: for what is asked again and again. */
  cellSoon(...at: Asked): Promise<number | null>;
  /** How much is seen of some cells through each of some cameras, in pixels of a small picture. */
  count(cells: ReadonlySet<number>, cameras: THREE.Camera[]): number[];
}

type Asked = [camera: THREE.Camera, x: number, y: number, width: number, height: number, throughCutouts?: boolean];

const SMALL = 256; // pixels a side of a small picture: what fills a thousandth of it still has some sixty

export function createPicker(renderer: THREE.WebGLRenderer, scene: THREE.Scene, model: Model, meta: Meta): Picker {
  const { width, height, cells, cellPixels } = meta.palette;
  const data = new Uint8Array(width * height * 4);
  // every pixel of a cell holds its index: low byte, high byte, and 255 as "something was hit"
  for (let i = 0; i < width * height; i++) {
    const c = Math.floor((i % width) / cellPixels);
    data.set([c & 255, c >> 8, c < cells ? 255 : 0, 255], i * 4);
  }
  const ids = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.UnsignedByteType);
  ids.minFilter = ids.magFilter = THREE.NearestFilter;
  ids.generateMipmaps = false;
  ids.flipY = false;
  ids.needsUpdate = true;
  const material = new THREE.MeshBasicMaterial({ map: ids, alphaTest: 0.5 });
  const everything = new THREE.MeshBasicMaterial({ map: ids }); // no cut-out: the hit is in the blue channel
  const nothing = new THREE.MeshBasicMaterial({ color: 0x000000 }); // the equipment: it hides what is behind it
  const target = new THREE.WebGLRenderTarget(1, 1);
  const clear = new THREE.Color();

  // what `draw` draws into a target, each cell in a colour that tells it
  function inCells(into: THREE.WebGLRenderTarget, throughCutouts: boolean, draw: () => void) {
    const layers = Object.values(model.layers);
    const saved = layers.map((l) => [l.mesh.material, l.prepassMesh.visible, l.veilMesh.visible] as const);
    const background = scene.background;
    const clearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(clear);
    for (const l of layers) {
      l.mesh.material = throughCutouts ? everything : material;
      l.prepassMesh.visible = l.veilMesh.visible = false;
    }
    const props: [THREE.Mesh, THREE.Mesh["material"]][] = [];
    scene.traverseVisible((o) => {
      if (o instanceof THREE.Mesh && !(o instanceof THREE.SkinnedMesh)) props.push([o, o.material]);
    });
    for (const [mesh] of props) mesh.material = nothing;
    scene.background = null;
    try {
      renderer.setRenderTarget(into);
      renderer.setClearColor(0x000000, 0);
      renderer.clear();
      draw();
    } finally {
      renderer.setRenderTarget(null);
      renderer.setClearColor(clear, clearAlpha);
      scene.background = background;
      layers.forEach((l, i) => {
        [l.mesh.material, l.prepassMesh.visible, l.veilMesh.visible] = saved[i];
      });
      for (const [mesh, own] of props) mesh.material = own;
    }
  }
  // the scene at one pixel
  function draw(...[camera, x, y, w, h, throughCutouts = false]: Asked) {
    const cam = camera as THREE.PerspectiveCamera | THREE.OrthographicCamera;
    cam.setViewOffset(w, h, Math.floor(x), Math.floor(y), 1, 1);
    try {
      inCells(target, throughCutouts, () => renderer.render(scene, cam));
    } finally {
      cam.clearViewOffset();
    }
  }
  const told = (pixels: Uint8Array, i = 0) => (pixels[i + 2] === 255 ? pixels[i] + (pixels[i + 1] << 8) : null);

  return {
    prepare() {
      const figure = [material, everything].map((m) => layersIn(model, () => m));
      renderer.setRenderTarget(target); // a program is made for what it draws into
      const made = [...figure, new THREE.Mesh(new THREE.BoxGeometry(), nothing)].map((drawn) =>
        renderer.compileAsync(drawn, new THREE.Camera(), scene),
      );
      renderer.setRenderTarget(null);
      return Promise.all(made);
    },
    sync(palette) {
      const alpha = palette.image.data as Uint8Array;
      for (let i = 3; i < data.length; i += 4) data[i] = alpha[i];
      ids.needsUpdate = true;
    },
    cell(...at) {
      draw(...at);
      const pixel = new Uint8Array(4);
      renderer.readRenderTargetPixels(target, 0, 0, 1, 1, pixel);
      return told(pixel);
    },
    async cellSoon(...at) {
      draw(...at);
      const pixel = new Uint8Array(4);
      await renderer.readRenderTargetPixelsAsync(target, 0, 0, 1, 1, pixel);
      return told(pixel);
    },
    count(of, cameras) {
      // the pictures one above the other, read at once
      const into = new THREE.WebGLRenderTarget(SMALL, SMALL * cameras.length);
      into.scissorTest = true;
      inCells(into, false, () => {
        for (const [i, camera] of cameras.entries()) {
          for (const area of [into.viewport, into.scissor]) area.set(0, i * SMALL, SMALL, SMALL);
          renderer.setRenderTarget(into);
          renderer.render(scene, camera);
        }
      });
      const size = 4 * SMALL * SMALL;
      const pixels = new Uint8Array(size * cameras.length);
      renderer.readRenderTargetPixels(into, 0, 0, SMALL, SMALL * cameras.length, pixels);
      into.dispose();
      const counts = cameras.map(() => 0);
      for (let i = 0; i < pixels.length; i += 4) {
        const cell = told(pixels, i);
        if (cell !== null && of.has(cell)) counts[Math.floor(i / size)]++;
      }
      return counts;
    },
  };
}

export interface SurfacePoint {
  layer: string;
  cell: number;
  point: Vec3; // where it is now
  vertex: number; // nearest vertex of the hit triangle, in the loaded GLB
}

/** Surface under a ray, skipping layers that are hidden and cells that are cut out (slow: debug use). */
export function surfaceAt(model: Model, meta: Meta, ray: THREE.Ray, alpha: Uint8Array): SurfacePoint | null {
  const { cells, width } = meta.palette;
  const raycaster = new THREE.Raycaster(ray.origin, ray.direction);
  const meshes = Object.values(model.layers)
    .filter((l) => l.visible)
    .map((l) => l.mesh);
  for (const mesh of meshes) mesh.computeBoundingSphere(); // the pose has changed since it was computed
  for (const hit of raycaster.intersectObjects(meshes, false)) {
    if (!hit.uv || !hit.face) continue;
    const cell = Math.min(cells - 1, Math.floor(hit.uv.x * cells));
    const cellPixels = width / cells;
    if (alpha[cell * cellPixels * 4 + 3] === 0) continue; // cut out in this mode
    const mesh = hit.object as THREE.SkinnedMesh;
    const skinned = new THREE.Vector3();
    let vertex = hit.face.a;
    let best = Infinity;
    for (const v of [hit.face.a, hit.face.b, hit.face.c]) {
      mesh.getVertexPosition(v, skinned);
      const d = mesh.localToWorld(skinned).distanceTo(hit.point);
      if (d < best) [best, vertex] = [d, v];
    }
    return { layer: mesh.name, cell, point: hit.point.toArray() as Vec3, vertex };
  }
  return null;
}
