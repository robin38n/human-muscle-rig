import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { Theme } from "./backdrop";
import { grain } from "./foam";
import type { BandProp, BoxProp, Finish, Meta, PropSpec, RingProp, Vec3 } from "./meta";
import { SHADE_LAYER } from "./model";
import { STRAP } from "./rings";
import { Net, block, bow, rod, slot, tape } from "./shapes";

const PLAIN: Finish = { color: [72, 76, 84], metalness: 0, roughness: 0.8 };
const PANEL = { maxWidth: 0.9, maxHeight: 1.3 };
const JOINT = 0.006;
const CRATE = { minDepth: 0.2, minHeight: 0.3, maxHeight: 1.0 };

export class Materials {
  #made = new Map<string, THREE.MeshStandardMaterial>();
  #finishes: Record<string, Finish>;
  #theme: Theme = "light";
  #room: () => THREE.Texture | null = () => null;
  #shown = false;
  #opacity = 1;

  constructor(finishes: Record<string, Finish> = {}) {
    this.#finishes = finishes;
  }

  of(name: string): THREE.MeshStandardMaterial {
    const known = this.#made.get(name);
    if (known) return known;
    const { metalness, roughness, color } = this.#look(name);
    const maps = name === "foam" && this.#finishes.foam ? grain(color) : {};
    const material = new THREE.MeshStandardMaterial({ metalness, roughness, transparent: true, ...maps });
    material.opacity = this.#opacity;
    material.depthWrite = this.#opacity === 1;
    material.name = name;
    this.#made.set(name, material);
    this.#dress(material);
    return material;
  }

  setOpacity(opacity: number) {
    if (opacity === this.#opacity) return;
    this.#opacity = opacity;
    for (const material of this.#made.values()) {
      material.opacity = opacity;
      material.depthWrite = opacity === 1;
    }
  }

  setScene(theme: Theme, room: () => THREE.Texture) {
    this.#theme = theme;
    this.#room = room;
    for (const material of this.#made.values()) this.#dress(material);
  }

  show() {
    if (this.#shown) return;
    this.#shown = true;
    for (const material of this.#made.values()) this.#dress(material);
  }

  #look(name: string): Finish {
    const finish = name.replace(/_deep$/, "");
    return Object.hasOwn(this.#finishes, finish) ? this.#finishes[finish] : PLAIN;
  }

  #dress(material: THREE.MeshStandardMaterial) {
    const look = this.#look(material.name);
    const tones = (this.#theme === "dark" && look.dark) || look;
    const [r, g, b] = (material.name.endsWith("_deep") && tones.deep) || tones.color;
    if (!material.map) material.color.setRGB(r / 255, g / 255, b / 255, THREE.SRGBColorSpace);
    if (!look.metalness || !this.#shown) return;
    material.envMap = this.#room();
    material.envMapIntensity = 0.7;
    material.needsUpdate = true;
  }
}

export function createRoom(renderer: THREE.WebGLRenderer): THREE.Texture {
  const { target, letGo } = drawRoom(renderer);
  letGo();
  return target.texture;
}

export async function prepareRoom(renderer: THREE.WebGLRenderer): Promise<() => void> {
  const made: Promise<unknown>[] = [];
  const render = { value: (...drawn: [THREE.Object3D, THREE.Camera]) => made.push(renderer.compileAsync(...drawn)) };
  const { target, letGo } = drawRoom(Object.create(renderer, { render }) as THREE.WebGLRenderer);
  await Promise.all(made);
  target.dispose();
  return letGo;
}

function drawRoom(renderer: THREE.WebGLRenderer) {
  const [generator, room] = [new THREE.PMREMGenerator(renderer), new RoomEnvironment()];
  const target = generator.fromScene(room, 0.04, 0.1, 100, { size: 64 });
  return { target, letGo: () => (generator.dispose(), room.dispose()) };
}

export async function loadSetups(base: string, meta: Meta, materials: Materials): Promise<Map<string, THREE.Group>> {
  const loader = new GLTFLoader();
  const loaded = await Promise.all(
    Object.entries(meta.setups).map(async ([name, setup]) => {
      const { scene } = await loader.loadAsync(base + setup.files.glb);
      scene.traverse((o) => {
        o.name = o.userData.name ?? o.name;
        if (o instanceof THREE.Mesh) o.material = materials.of((o.material as THREE.Material).name);
      });
      for (const prop of setup.props ?? [])
        if (prop.kind === "band") scene.getObjectByName(prop.id)?.add(strand(prop, materials));
      scene.traverse((o) => o.layers.enable(SHADE_LAYER));
      scene.name = name;
      scene.visible = false;
      return [name, scene] as const;
    }),
  );
  return new Map(loaded);
}

export function propsOf(name: string, props: PropSpec[], materials: Materials): THREE.Group {
  const group = new THREE.Group();
  group.name = name;
  group.visible = false;
  for (const prop of props) {
    const node = new THREE.Group();
    node.name = prop.id;
    node.position.fromArray(prop.at);
    for (const mesh of drawn(prop, materials)) node.add(mesh);
    group.add(node);
  }
  group.traverse((o) => o.layers.enable(SHADE_LAYER));
  return group;
}

export function dropProps(group: THREE.Group) {
  group.removeFromParent();
  group.traverse((o) => o instanceof THREE.Mesh && o.geometry.dispose());
}

export function showSetup(setups: Map<string, THREE.Group>, name: string | null) {
  for (const [id, group] of setups) group.visible = id === name;
}

function drawn(prop: PropSpec, materials: Materials): THREE.Mesh[] {
  if (prop.finish === "none") return [];
  if (prop.kind === "ring") return ring(prop, materials);
  if (prop.kind === "band") return [strand(prop, materials)];
  if (prop.kind === "box") return box(prop, materials);
  const net = prop.finish === "tape" ? tape(prop) : prop.bend && prop.axis !== "y" ? bow(prop) : rod(prop);
  return [new THREE.Mesh(net.geometry(), materials.of(prop.finish ?? "plain"))];
}

function box({ size, edge = 0, finish = "plain" }: BoxProp, materials: Materials): THREE.Mesh[] {
  const [face, deep] = [new Net(), new Net()];
  const [width, height, depth] = size;
  if (finish === "concrete") {
    const across = width >= depth ? 0 : 2;
    const count = [1, Math.ceil(height / PANEL.maxHeight - 1e-9), 1];
    count[across] = Math.ceil(size[across] / PANEL.maxWidth - 1e-9);
    const panel = size.map((s, k) => (s - (count[k] - 1) * JOINT) / count[k]) as Vec3;
    const place = (n: number, k: number) => (n - (count[k] - 1) / 2) * (panel[k] + JOINT);
    for (let i = 0; i < count[across]; i++)
      for (let j = 0; j < count[1]; j++)
        block(face, panel, edge, across ? [0, place(j, 1), place(i, 2)] : [place(i, 0), place(j, 1), 0]);
    if (count[across] * count[1] > 1) block(deep, size.map((s) => s - 2 * JOINT) as Vec3, 0);
  } else {
    block(face, size, edge);
    if (finish === "wood" && depth >= CRATE.minDepth && height >= CRATE.minHeight && height <= CRATE.maxHeight)
      for (const side of [1, -1]) slot(deep, size, side);
  }
  const meshes = [new THREE.Mesh(face.geometry(), materials.of(finish))];
  if (!deep.empty) meshes.push(new THREE.Mesh(deep.geometry(), materials.of(`${finish}_deep`)));
  return meshes;
}

function ring(prop: RingProp, materials: Materials): THREE.Mesh[] {
  const torus = new THREE.TorusGeometry(prop.radius, prop.tube, 16, 48).rotateY(Math.PI / 2);
  const band = new THREE.BoxGeometry(STRAP.thickness, prop.strap, STRAP.width).translate(0, -prop.strap / 2, 0);
  const tube = new THREE.Mesh(torus, materials.of(prop.finish ?? "plain"));
  const strap = new THREE.Mesh(band, materials.of(prop.finish ? "textile" : "plain"));
  tube.name = "ring";
  tube.position.set(0, -(prop.strap + prop.radius), 0);
  strap.name = "strap";
  return [tube, strap];
}

function strand(prop: BandProp, materials: Materials): THREE.Mesh {
  const round = new THREE.CylinderGeometry(prop.radius, prop.radius, 1, 16);
  const mesh = new THREE.Mesh(round, materials.of(prop.finish ?? "plain"));
  mesh.name = "band";
  mesh.visible = false;
  return mesh;
}
