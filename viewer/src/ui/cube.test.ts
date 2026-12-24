import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { PRESETS, type Preset } from "../engine/navigate";
import type { Side } from "../engine/sight";
import { FACES, besideOf, cubeTurn, facing, middleOf, nearly, sideOf, straightOn } from "./cube";

const at = (azimuth: number, elevation: number): Side => ({
  azimuth: THREE.MathUtils.degToRad(azimuth),
  elevation: THREE.MathUtils.degToRad(elevation),
});
const FRONT = at(0, 0);
const face = (id: string) => FACES.find((f) => f.id === id)!;

// A CSS turn as a matrix: CSS writes them as three.js does, only that its y goes down.
function turn(css: string): THREE.Matrix4 {
  const [, axis, degrees] = css.match(/rotate([XY])\((.+)deg\)/)!;
  const angle = THREE.MathUtils.degToRad(Number(degrees));
  return axis === "X" ? new THREE.Matrix4().makeRotationX(angle) : new THREE.Matrix4().makeRotationY(angle);
}
const lies = (side: Side) =>
  new THREE.Matrix4().fromArray(
    cubeTurn(side)
      .match(/-?[\d.]+(?=[,)])/g)!
      .map(Number),
  );

describe("the cube of the figure's sides", () => {
  it("has the six views of the keys on its faces, and 26 pieces in all", () => {
    for (const face of FACES) {
      const { azimuth, elevation } = sideOf(middleOf(face), FRONT);
      expect(azimuth).toBeCloseTo(PRESETS[face.id as Preset].azimuth);
      expect(elevation).toBeCloseTo(PRESETS[face.id as Preset].elevation);
    }
    expect(new Set(FACES.flatMap((f) => f.pieces.map((p) => p.join()))).size).toBe(26);
  });

  it("draws every piece where it lies on the cube", () => {
    for (const { turn: css, pieces } of FACES) {
      for (const [i, [left, up, front]] of pieces.entries()) {
        const drawn = new THREE.Vector3((i % 3) - 1, Math.floor(i / 3) - 1, 1).applyMatrix4(turn(css));
        expect(drawn.distanceTo(new THREE.Vector3(left, -up, front))).toBeLessThan(1e-9);
      }
    }
  });

  it("lies as the figure is seen: a face is as far in front as it is turned to whoever looks", () => {
    for (const side of [FRONT, at(30, 20), at(-120, -40), at(180, 0), at(60, 90)]) {
      for (const f of FACES) {
        const out = new THREE.Vector3(0, 0, 1).applyMatrix4(lies(side).multiply(turn(f.turn)));
        expect(out.z).toBeCloseTo(facing(middleOf(f), side), 4);
      }
    }
    // from the front the figure's left is on the right of the picture, and its head up
    const drawn = (id: string) => new THREE.Vector3(0, 0, 1).applyMatrix4(lies(FRONT).multiply(turn(face(id).turn)));
    expect(drawn("left").x).toBeCloseTo(1);
    expect(drawn("top").y).toBeCloseTo(-1);
  });

  it("shows the side of the piece pressed, straight on", () => {
    for (const piece of FACES.flatMap((f) => f.pieces)) {
      const { azimuth, elevation } = sideOf(piece, FRONT);
      expect(facing(piece, at(azimuth, elevation))).toBeCloseTo(1);
    }
    expect(sideOf([1, 1, 1], FRONT).azimuth).toBeCloseTo(45);
  });

  it("keeps the picture the way up it is from straight above, to the nearest quarter", () => {
    expect(sideOf([0, 1, 0], at(100, 10))).toEqual({ azimuth: 90, elevation: 90 });
    expect(sideOf([0, -1, 0], at(-170, 10))).toEqual({ azimuth: -180, elevation: -90 });
  });

  it("ends a turn by hand on a side it almost reached", () => {
    expect(nearly(at(5, -4))!.join()).toBe("0,0,1");
    expect(nearly(at(41, 33))!.join()).toBe("1,1,1");
    expect(nearly(at(20, 0))).toBeNull();
  });

  it("leads from a face seen straight on to those beside it", () => {
    expect([at(0, 0), at(90, 5), at(40, 90)].map(straightOn)).toEqual([true, true, true]);
    expect([at(20, 0), at(45, 35)].map(straightOn)).toEqual([false, false]);
    expect(besideOf(FRONT, "right")).toEqual(PRESETS.left); // what lies on the right of the picture is the figure's left
    expect(besideOf(FRONT, "left")).toEqual(PRESETS.right);
    expect(besideOf(FRONT, "up")).toEqual(PRESETS.top);
    expect(besideOf(at(90, 90), "down")).toEqual(PRESETS.left); // from above, down the side that lies at the foot
    expect(besideOf(at(0, 90), "up")).toEqual(PRESETS.back); // and on over the head
    expect(besideOf(at(0, -90), "up")).toEqual(PRESETS.front);
    expect(besideOf(at(0, -90), "down")).toEqual(PRESETS.back);
  });
});
