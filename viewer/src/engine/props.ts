// The equipment as drawn (docs/INTEGRATION.md, "Equipment"): a setup's file, or for the setups of motion files the same
// drawing made here (pipeline/props.py `Prop.surfaces`), each prop in what it is made of. The metal reflects a room that
// only the props see: the figure's light stays as it is.
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { Theme } from "./backdrop";
import { grain } from "./foam";
import type { Finish, Meta, PropSpec, Vec3 } from "./meta";
import { SHADE_LAYER } from "./model";
import { STRAP } from "./rings";
import { Net, block, bow, rod, slot, tape } from "./shapes";

/** A prop without a finish, or with one this viewer does not know: as metadata before 1.1.0 has them all. */
const PLAIN: Finish = { color: [72, 76, 84], metalness: 0, roughness: 0.8 };
// what a finish adds to a box, metres (pipeline/props.py)
const PANEL = [0.9, 1.3]; // concrete: the widest and highest panel
const JOINT = 0.006; // how far apart the panels are, over a core as far back
const CRATE = [0.2, 0.3, 1.0]; // wood: sides at least so wide, and from so high to so high, have a hand slot

/** What the props of a figure are made of: one material for each finish, shared by all that have it. */
export class Materials {
  #made = new Map<string, THREE.MeshStandardMaterial>();
  #finishes: Record<string, Finish>;
  #theme: Theme = "light";
  #room: () => THREE.Texture | null = () => null;
  #shown = false; // some of the props have been on stage, or are about to
  #opacity = 1;

  constructor(finishes: Record<string, Finish> = {}) {
    this.#finishes = finishes;
  }

  /** The material of a finish, or of what lies deep in it (`wood_deep`), as the setup files name them. */
  of(name: string): THREE.MeshStandardMaterial {
    const known = this.#made.get(name);
    if (known) return known;
    const { metalness, roughness, color } = this.#look(name);
    const maps = name === "foam" && this.#finishes.foam ? grain(color) : {};
    // drawn as if it could be seen through from the start: a change of that would have the graphics card make its
    // programs anew, in the middle of a movement
    const material = new THREE.MeshStandardMaterial({ metalness, roughness, transparent: true, ...maps });
    material.opacity = this.#opacity;
    material.depthWrite = this.#opacity === 1;
    material.name = name;
    this.#made.set(name, material);
    this.#dress(material);
    return material;
  }

  /** How much is seen of the props, while a figure changes them or is seen through them (1: all). */
  setOpacity(opacity: number) {
    if (opacity === this.#opacity) return;
    this.#opacity = opacity;
    for (const material of this.#made.values()) {
      material.opacity = opacity;
      material.depthWrite = opacity === 1; // the x-ray veil is drawn after them, also behind what is seen through
    }
  }

  /** The scene the props stand in: its theme, and the room their metal reflects. */
  setScene(theme: Theme, room: () => THREE.Texture) {
    this.#theme = theme;
    this.#room = room;
    for (const material of this.#made.values()) this.#dress(material);
  }

  /** Props come on stage: their metal gets the room it reflects, which nobody waits for before. */
  show() {
    if (this.#shown) return;
    this.#shown = true;
    for (const material of this.#made.values()) this.#dress(material);
  }

  #look = (name: string) => this.#finishes[name.replace(/_deep$/, "")] ?? PLAIN;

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

/** What metal reflects: a lit room, made once for a renderer. */
export function createRoom(renderer: THREE.WebGLRenderer): THREE.Texture {
  const { target, letGo } = drawRoom(renderer);
  letGo();
  return target.texture;
}

/**
 * Have the graphics card make the programs that `createRoom` draws with, while the page goes on: half a second of waiting at
 * a first visit. They are there until they are let go of.
 */
export async function prepareRoom(renderer: THREE.WebGLRenderer): Promise<() => void> {
  // three.js names none of them: it goes through the drawing, with a renderer that has each program made instead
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

/**
 * The props of every setup, loaded from their GLBs and hidden; `showSetup` picks the one on stage. A band's node is
 * empty in the files: its strand is added here, to be drawn between its ends each frame (engine/bands.ts).
 */
export async function loadSetups(base: string, meta: Meta, materials: Materials): Promise<Map<string, THREE.Group>> {
  const loader = new GLTFLoader();
  const loaded = await Promise.all(
    Object.entries(meta.setups).map(async ([name, setup]) => {
      const { scene } = await loader.loadAsync(base + setup.files.glb);
      scene.traverse((o) => {
        o.name = o.userData.name ?? o.name; // the loader numbers names that repeat: each ring's node holds a `ring`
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

/** The props of a setup of a motion file, as the setup files draw theirs. */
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

/** Show the props of one setup, or none when `name` is null. */
export function showSetup(setups: Map<string, THREE.Group>, name: string | null) {
  for (const [id, group] of setups) group.visible = id === name;
}

// What is drawn of a prop, about its `at`; nothing of one that only marks a place for a hold.
function drawn(prop: PropSpec, materials: Materials): THREE.Mesh[] {
  if (prop.finish === "none") return [];
  if (prop.kind === "ring") return ring(prop, materials);
  if (prop.kind === "band") return [strand(prop, materials)];
  if (prop.kind === "box") return box(prop, materials);
  const net = prop.finish === "tape" ? tape(prop) : prop.bend && prop.axis !== "y" ? bow(prop) : rod(prop);
  return [new THREE.Mesh(net.geometry(), materials.of(prop.finish ?? "plain"))];
}

// A box as its finish draws it: concrete in panels over a core, a wooden crate with a hand slot in its left and right side.
function box({ size, edge = 0, finish = "plain" }: PropSpec, materials: Materials): THREE.Mesh[] {
  const [face, deep] = [new Net(), new Net()];
  const [width, height, depth] = size!;
  if (finish === "concrete") {
    const across = width >= depth ? 0 : 2;
    const count = [1, Math.ceil(height / PANEL[1] - 1e-9), 1];
    count[across] = Math.ceil(size![across] / PANEL[0] - 1e-9);
    const panel = size!.map((s, k) => (s - (count[k] - 1) * JOINT) / count[k]) as Vec3;
    const place = (n: number, k: number) => (n - (count[k] - 1) / 2) * (panel[k] + JOINT);
    for (let i = 0; i < count[across]; i++)
      for (let j = 0; j < count[1]; j++)
        block(face, panel, edge, across ? [0, place(j, 1), place(i, 2)] : [place(i, 0), place(j, 1), 0]);
    if (count[across] * count[1] > 1) block(deep, size!.map((s) => s - 2 * JOINT) as Vec3, 0);
  } else {
    block(face, size!, edge);
    if (finish === "wood" && depth >= CRATE[0] && height >= CRATE[1] && height <= CRATE[2])
      for (const side of [1, -1]) slot(deep, size!, side);
  }
  const meshes = [new THREE.Mesh(face.geometry(), materials.of(finish))];
  if (!deep.empty) meshes.push(new THREE.Mesh(deep.geometry(), materials.of(`${finish}_deep`)));
  return meshes;
}

// A ring as it hangs and its strap, which engine/rings.ts turns with the hand that holds the ring.
function ring(prop: PropSpec, materials: Materials): THREE.Mesh[] {
  const torus = new THREE.TorusGeometry(prop.radius, prop.tube, 16, 48).rotateY(Math.PI / 2);
  const band = new THREE.BoxGeometry(STRAP.thickness, prop.strap, STRAP.width).translate(0, -prop.strap! / 2, 0);
  const tube = new THREE.Mesh(torus, materials.of(prop.finish ?? "plain"));
  const strap = new THREE.Mesh(band, materials.of(prop.finish ? "textile" : "plain"));
  tube.name = "ring";
  tube.position.set(0, -(prop.strap! + prop.radius!), 0);
  strap.name = "strap";
  return [tube, strap];
}

/** A band's strand, hidden until placed: a cylinder along y of height 1 and the band's radius (engine/bands.ts). */
function strand(prop: PropSpec, materials: Materials): THREE.Mesh {
  const round = new THREE.CylinderGeometry(prop.radius, prop.radius, 1, 16);
  const mesh = new THREE.Mesh(round, materials.of(prop.finish ?? "plain"));
  mesh.name = "band";
  mesh.visible = false;
  return mesh;
}
