import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { PRESETS, type Preset } from "../engine/navigate";
import type { Side } from "../engine/sight";
import { REACH, endAt, endsFrom, pressed, settled } from "./axes";

const { degToRad } = THREE.MathUtils;
const at = (azimuth: number, elevation: number): Side => ({
  azimuth: degToRad(azimuth),
  elevation: degToRad(elevation),
});
const from = (side: Preset) => at(PRESETS[side].azimuth, PRESETS[side].elevation);
const FRONT = at(0, 0);
const TURNED = [at(30, 20), at(-120, -40), at(160, 35), at(-65, 10)];
const seen = (end: Preset, side: Side) => endsFrom(side).find((e) => e.side === end)!;
const ACROSS: Record<Preset, Preset> = {
  front: "back",
  back: "front",
  left: "right",
  right: "left",
  top: "bottom",
  bottom: "top",
};
// where the sides lie in the model's files (docs/INTEGRATION.md)
const WAYS: Record<Preset, [number, number, number]> = {
  left: [1, 0, 0],
  right: [-1, 0, 0],
  top: [0, 1, 0],
  bottom: [0, -1, 0],
  front: [0, 0, 1],
  back: [0, 0, -1],
};

// a camera two metres off that looks at the middle, turned as the view turns its own (engine/view.ts)
function cameraAt({ azimuth, elevation }: Side): THREE.Camera {
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 4);
  camera.position.setFromSphericalCoords(2, Math.PI / 2 - elevation, azimuth);
  camera.rotation.set(-elevation, azimuth, 0, "YXZ");
  camera.updateMatrixWorld();
  return camera;
}

describe("the model's axes", () => {
  it("lie as the camera sees them", () => {
    for (const side of [...TURNED, FRONT, from("back"), from("left"), from("top"), at(60, -90)]) {
      for (const end of endsFrom(side)) {
        const { x, y, z } = new THREE.Vector3(...WAYS[end.side]).project(cameraAt(side));
        expect(end.x).toBeCloseTo(x * REACH);
        expect(end.y).toBeCloseTo(-y * REACH);
        expect(end.near).toBeCloseTo(-2 * z); // the picture is four metres deep, the middle half way
      }
    }
    // from the front the figure's left is on the right of the picture, and its head up
    expect(seen("left", FRONT)).toMatchObject({ axis: "x", way: 1, x: REACH });
    expect(seen("top", FRONT)).toMatchObject({ axis: "y", way: 1, y: -REACH });
    expect(seen("front", FRONT)).toMatchObject({ axis: "z", way: 1, near: 1 });
  });

  it("are drawn from the farthest end to the nearest, the quieter the more one points away", () => {
    for (const side of TURNED) {
      const near = endsFrom(side).map((end) => end.near);
      expect(near).toEqual([...near].sort((a, b) => a - b));
    }
    for (const { near, away } of TURNED.flatMap(endsFrom)) {
      if (near >= 0) expect(away).toBe(0);
      else expect(away).toBeGreaterThan(0);
    }
    expect(seen("back", at(15, 5)).away).toBe(1);
    expect(seen("right", at(10, 0)).away).toBeCloseTo(0.5, 1); // on its way from one tone to the other
  });

  it("lead from every knob to its side, as its key does", () => {
    for (const side of TURNED) {
      for (const end of endsFrom(side)) {
        expect(endAt(endsFrom(side), { x: end.x, y: end.y, room: 12 })?.side).toBe(end.side);
        const to = pressed(end, side);
        expect(to.elevation).toBe(PRESETS[end.side].elevation);
        if (!to.elevation) expect(to).toEqual(PRESETS[end.side]);
      }
    }
  });

  it("lead to the other side from the knob that points at the viewer", () => {
    for (const side of Object.keys(PRESETS) as Preset[]) {
      const front = endAt(endsFrom(from(side)), { x: 0, y: 0, room: 12 })!;
      expect(front.side).toBe(side);
      expect(pressed(front, from(side)).elevation).toBeCloseTo(PRESETS[ACROSS[side]].elevation);
      if (!PRESETS[side].elevation) expect(pressed(front, from(side))).toEqual(PRESETS[ACROSS[side]]);
    }
    expect(pressed(seen("front", at(3, 0)), at(3, 0))).toEqual(PRESETS.front); // almost there: straight first
  });

  it("keep the picture the way up it is from straight above and below, to the nearest quarter", () => {
    expect(pressed(seen("top", FRONT), at(100, 10))).toEqual({ azimuth: 90, elevation: 90 });
    expect(pressed(seen("bottom", FRONT), at(-170, 10))).toEqual({ azimuth: -180, elevation: -90 });
    expect(pressed(seen("top", FRONT), at(90, 90))).toEqual({ azimuth: 90, elevation: -90 });
  });

  it("give a press to the front one of the knobs within reach, and none beside them", () => {
    const side = at(180, 12); // the back points at the viewer, just below the front behind it
    const [front, back] = [seen("front", side), seen("back", side)];
    const between = { x: 0, y: (front.y + back.y) / 2 };
    expect(endAt(endsFrom(side), { ...between, room: 18 })?.side).toBe("back");
    expect(endAt(endsFrom(side), { x: 0, y: front.y - 6, room: 12 })?.side).toBe("front");
    expect(endAt(endsFrom(FRONT), { x: 25, y: 25, room: 18 })).toBeUndefined();
  });

  it("take a turn by hand to an end that almost points at the viewer", () => {
    expect(settled(at(5, -4))).toEqual(PRESETS.front);
    expect(settled(at(95, 85))).toEqual({ azimuth: 90, elevation: 90 });
    expect(settled(at(20, 0))).toBeNull();
    expect(settled(at(45, 35))).toBeNull();
  });
});
