import { existsSync, readFileSync } from "node:fs";
import { basename } from "node:path";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Meta, PropSpec } from "./meta";
import { loadSetups, propsOf } from "./model";
import { hanging, held, placeRings, ringGrip, ringHold, ringsOf, ringTargets } from "./rings";

const RING: PropSpec = { id: "ring_r", kind: "ring", at: [-0.25, 3, 0], strap: 0.5, radius: 0.104, tube: 0.014 };
const v = (a: number[]) => new THREE.Vector3(...a);
const dist = new URL("../../../unreleased/dist/", import.meta.url);
const meta = new URL("human-muscle-rig.json", dist);

afterEach(() => vi.unstubAllGlobals());

describe("rings (pipeline/props.py Prop.grip and Prop.held)", () => {
  it("holds a hand where the strap is taut: plumb, swung and leaning", () => {
    expect(ringGrip(RING)).toEqual([-0.25, 3 - 0.5 - 0.208, 0].map((x) => expect.closeTo(x, 12)));
    for (const [swing, tilt] of [
      [[0.04, 0], 20],
      [[-0.1, 0.1], -30],
    ] as [[number, number], number][]) {
      const grip = v(ringGrip(RING, swing, tilt));
      const parts = held(RING, grip, v([0, 0, 1]), v([-1, 0, 0]), tilt);
      expect(parts.length).toBeCloseTo(RING.strap!, 12); // the strap neither stretches nor sags
      expect(parts.strap.stretch).toBeCloseTo(1, 12);
      const centre = parts.ring.position.clone().add(v(RING.at));
      expect(centre.distanceTo(grip)).toBeCloseTo(RING.radius!, 12);
    }
    expect(() => ringGrip(RING, [0.8, 0])).toThrow(/swung up to its strap's top/);
    expect(() => ringGrip(RING, [0, 0], 90)).toThrow(/leans less than 90 degrees/);
  });

  it("moves a ring held at another place or tilt between the keys, on the sphere its taut strap holds it on", () => {
    const from = { kind: "point" as const, prop: "ring_r", point: ringGrip(RING, [0.04, 0], 20), tilt: 20 };
    const to = { kind: "point" as const, prop: "ring_r", point: ringGrip(RING, [-0.06, 0.02], 30), tilt: 30, from: 0 };
    const holds = [
      { time: 0, hold: { palm_r: from } },
      { time: 0.5, hold: { palm_r: to } },
    ];
    for (let f = 0; f <= 15; f++) {
      const moved = ringTargets(holds, [RING], f).palm_r as typeof from;
      const s = f / 15;
      expect(moved.tilt).toBeCloseTo(20 + 10 * s * s * (3 - 2 * s), 9); // eased as the keys ease
      const phi = (moved.tilt * Math.PI) / 180;
      const reach = 2 * 0.104 * Math.cos(phi) + Math.sqrt(0.25 - (2 * 0.104 * Math.sin(phi)) ** 2);
      expect(v(moved.point).distanceTo(v(RING.at))).toBeCloseTo(reach, 12);
    }
    expect(ringHold(holds, [RING], 0.5)!.palm_r).toEqual({ ...to, from: undefined, point: expect.anything() });
    expect(ringTargets(holds.slice(0, 1), [RING], 7)).toEqual({}); // a ring that does not move
  });

  it("puts the ring and the strap of a setup's group where the hand holds them, else hanging", () => {
    const group = propsOf("rings", [RING]);
    const node = group.getObjectByName("ring_r")!;
    expect(node.position.toArray()).toEqual(RING.at);
    expect(node.getObjectByName("ring")!.position.toArray()).toEqual([0, -0.604, 0].map((x) => expect.closeTo(x, 12)));
    const grip = ringGrip(RING, [0.04, 0], 20);
    // a hand whose joint sits at the grip, turned as in the rest pose
    const anchors = { palm_r: { joint: "hand_r", offset: [0, 0, 0], region: [], along: [0, 0, 1], back: [-1, 0, 0] } };
    const hold = { palm_r: { kind: "point" as const, prop: "ring_r", point: grip, tilt: 20 } };
    const rings = ringsOf([RING], hold, anchors as never, () => new THREE.Matrix4().makeTranslation(...grip));
    placeRings(group, rings);
    const ring = node.getObjectByName("ring")!;
    expect(ring.position.distanceTo(rings.get("ring_r")!.ring.position)).toBe(0);
    expect(node.getObjectByName("strap")!.scale.y).toBeCloseTo(1, 12);
    placeRings(
      group,
      ringsOf([RING], null, {}, () => new THREE.Matrix4()),
    );
    expect(ring.position.toArray()).toEqual(hanging(RING).ring.position.toArray());
  });

  it.skipIf(!existsSync(meta))("finds both rings of the setup's file by the names it gives their parts", async () => {
    // the loader's fetch, from the disk
    vi.stubGlobal("fetch", async ({ url }: Request) => {
      const bytes = readFileSync(new URL(basename(url), dist));
      return { ok: true, status: 200, url, arrayBuffer: async () => new Uint8Array(bytes).buffer };
    });
    const { setups } = JSON.parse(readFileSync(meta, "utf8")) as Meta;
    const loaded = await loadSetups("http://rig/", { setups: { rings: setups.rings } } as unknown as Meta);
    for (const id of ["ring_r", "ring_l"]) {
      const parts = loaded.get("rings")!.getObjectByName(id)!.children;
      expect(parts.map((part) => part.name)).toEqual(["ring", "strap"]);
    }
  });
});
