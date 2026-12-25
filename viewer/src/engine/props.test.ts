import { existsSync, readFileSync } from "node:fs";
import { basename } from "node:path";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { VISION, distance, hex } from "../vision";
import type { Finish, Meta, PropSpec, Vec3 } from "./meta";
import { HIGHLIGHT } from "./palette";
import { Materials, loadSetups, propsOf } from "./props";
import { ROLE_COLORS, ROLE_LIGHT } from "./roles";

const root = new URL("../../../", import.meta.url);
const read = (path: string) => JSON.parse(readFileSync(new URL(path, root), "utf8"));

const STEEL: Finish = { color: [172, 175, 180], dark: { color: [140, 143, 148] }, metalness: 1, roughness: 0.4 };
const WOOD: Finish = {
  color: [220, 206, 182],
  deep: [60, 52, 42],
  dark: { color: [126, 111, 90], deep: [30, 26, 21] },
  metalness: 0,
  roughness: 0.7,
};
const srgb = (material: THREE.MeshStandardMaterial) =>
  material.color
    .clone()
    .convertLinearToSRGB()
    .toArray()
    .map((c) => Math.round(255 * c));

/** What is drawn under a group: its corners, and its triangles by what they are drawn in. */
function drawing(group: THREE.Object3D) {
  group.updateMatrixWorld(true);
  const box = new THREE.Box3();
  const triangles: Record<string, number> = {};
  group.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    box.expandByObject(o, true);
    triangles[o.material.name] = (triangles[o.material.name] ?? 0) + o.geometry.index!.count / 3;
  });
  return { low: box.min.toArray(), high: box.max.toArray(), triangles };
}

describe("a prop of a motion file", () => {
  interface Drawn {
    prop: PropSpec;
    low?: Vec3;
    high?: Vec3;
    triangles: Record<string, number>;
  }
  // the pipeline's drawing is held to the same (tests/test_props.py)
  const { $comment: _, ...drawn } = read("tests/data/equipment.json") as Record<string, Drawn>;

  it.each(Object.entries(drawn))("is drawn as its words say: %s", (_, { prop, low, high, triangles }) => {
    const group = propsOf("s", [prop], new Materials());
    const found = drawing(group);
    expect(group.children.map((node) => [node.name, node.position.toArray()])).toEqual([["a", prop.at]]);
    expect(found.triangles).toEqual(triangles);
    if (!low || !high) return;
    expect(found.low).toEqual(low.map((x) => expect.closeTo(x, 6)));
    expect(found.high).toEqual(high.map((x) => expect.closeTo(x, 6)));
  });

  it.each(Object.entries(drawn))("faces outward, with unit normals: %s", (_, { prop }) => {
    propsOf("s", [prop], new Materials()).traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      const { position, normal } = o.geometry.attributes;
      const at = (from: THREE.BufferAttribute, k: number) => new THREE.Vector3().fromBufferAttribute(from, k);
      const corners: number[] = Array.from(o.geometry.index!.array);
      for (let k = 0; k < corners.length; k += 3) {
        const [a, b, c] = [0, 1, 2].map((i) => at(position, corners[k + i]));
        const facing = b.sub(a).cross(c.sub(a));
        const normals = [0, 1, 2].map((i) => at(normal, corners[k + i]));
        for (const n of normals) expect(n.length()).toBeCloseTo(1, 5);
        expect(facing.dot(normals[0].add(normals[1]).add(normals[2]))).toBeGreaterThan(0);
      }
    });
  });
});

describe("what props are made of", () => {
  it("is one material for each finish, plain where the word is not known", () => {
    const materials = new Materials({ steel: STEEL, wood: WOOD });
    expect(materials.of("wood")).toBe(materials.of("wood"));
    expect(srgb(materials.of("wood"))).toEqual(WOOD.color);
    expect(srgb(materials.of("wood_deep"))).toEqual(WOOD.deep);
    expect(materials.of("wood_deep").roughness).toBe(WOOD.roughness);
    for (const none of [materials.of("gold"), new Materials().of("steel")]) {
      expect(srgb(none)).toEqual([72, 76, 84]);
      expect([none.metalness, none.roughness]).toEqual([0, 0.8]);
    }
  });

  it("takes the colours of a dark scene, and only metal reflects the room", () => {
    const materials = new Materials({ steel: STEEL, wood: WOOD });
    const [steel, wood, deep] = ["steel", "wood", "wood_deep"].map((name) => materials.of(name));
    const room = new THREE.Texture();
    const made = vi.fn(() => room);
    materials.setScene("dark", made);
    expect([steel, wood, deep].map(srgb)).toEqual([STEEL.dark!.color, WOOD.dark!.color, WOOD.dark!.deep]);
    expect([steel.envMap, made.mock.calls.length]).toEqual([null, 0]); // until some of it comes on stage
    materials.show();
    expect([steel.envMap, wood.envMap, deep.envMap]).toEqual([room, null, null]);
    expect(srgb(materials.of("gold"))).toEqual([72, 76, 84]); // a finish without colours of its own for the dark
    materials.setScene("light", () => room);
    expect([steel, wood, deep].map(srgb)).toEqual([STEEL.color, WOOD.color, WOOD.deep]);
  });
});

describe("the setups of the built model", () => {
  const dist = new URL("unreleased/dist/", root);
  const path = new URL("human-muscle-rig.json", dist);
  const meta: Meta | null = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : null;
  afterEach(() => vi.unstubAllGlobals());

  it.skipIf(!meta?.finishes)(
    "come from their files as propsOf draws them, each node by the name it has there",
    async () => {
      // the loader's fetch, from the disk
      vi.stubGlobal("fetch", async ({ url }: Request) => {
        const bytes = readFileSync(new URL(basename(url), dist));
        return { ok: true, status: 200, url, arrayBuffer: async () => new Uint8Array(bytes).buffer };
      });
      const materials = new Materials(meta!.finishes);
      const setups = await loadSetups("http://rig/", meta!, materials);
      expect([...setups.keys()]).toEqual(Object.keys(meta!.setups));
      for (const [name, group] of setups) {
        const props = meta!.setups[name].props!;
        const [file, made] = [drawing(group), drawing(propsOf(name, props, materials))];
        expect(file.triangles, name).toEqual(made.triangles);
        expect(file.low, name).toEqual(made.low.map((x) => expect.closeTo(x, 5)));
        expect(file.high, name).toEqual(made.high.map((x) => expect.closeTo(x, 5)));
      }
      // the loader numbers names that repeat, and a ring is turned by the names of its two parts (engine/rings.ts)
      const parts = (id: string) =>
        setups
          .get("rings")!
          .getObjectByName(id)!
          .children.map((child) => child.name);
      expect([parts("ring_r"), parts("ring_l")]).toEqual([
        ["ring", "strap"],
        ["ring", "strap"],
      ]);
    },
  );

  it.skipIf(!meta?.finishes)("have no colour that means something on the figure", () => {
    const meanings = [HIGHLIGHT, ...Object.values(ROLE_COLORS), ...Object.values(ROLE_LIGHT)];
    for (const [name, look] of Object.entries(meta!.finishes!)) {
      for (const color of [look.color, look.dark?.color ?? look.color]) {
        const neutral = Math.min(...color) > 0.7 * Math.max(...color);
        const nearest = Math.min(...meanings.map((other) => distance(hex(color), hex(other), VISION.full)));
        if (!neutral) expect(nearest, name).toBeGreaterThan(0.15);
      }
    }
  });
});
