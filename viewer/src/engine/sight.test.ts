import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  type Lens,
  type Sight,
  alike,
  axesOf,
  centred,
  deepened,
  distanceOf,
  fitted,
  moved,
  seen,
  spanFor,
  turned,
  turnedInPlace,
  zoomed,
} from "./sight";

const tan = Math.tan(THREE.MathUtils.degToRad(17.5));
const DEEP: Lens = { tan, aspect: 1.5, parallel: false };
const FLAT: Lens = { ...DEEP, parallel: true };
const front: Sight = { target: new THREE.Vector3(0, 1, 0), azimuth: 0, elevation: 0, span: 2 };
const corners = (x: number, y: number, z: number, at = [0, 1, 0]) =>
  [0, 1, 2, 3, 4, 5, 6, 7].map(
    (i) => new THREE.Vector3(at[0] + (i & 1 ? x : -x), at[1] + (i & 2 ? y : -y), at[2] + (i & 4 ? z : -z)),
  );
const places = (points: THREE.Vector3[], sight: Sight, lens: Lens) => seen(points, sight, lens).map((p) => p!);
const farthest = (points: THREE.Vector3[], sight: Sight, lens: Lens) =>
  Math.max(...places(points, sight, lens).flatMap(([x, y]) => [Math.abs(x), Math.abs(y)]));

describe("a sight", () => {
  it("looks at the front from +Z, and a quarter turn on from the figure's left", () => {
    expect(axesOf(front).out.toArray()).toEqual([0, 0, 1]);
    const left = axesOf({ azimuth: Math.PI / 2, elevation: 0 });
    expect(left.out.x).toBeCloseTo(1);
    expect(left.right.z).toBeCloseTo(-1); // the figure's front is on the picture's left
    const { right, up, out } = axesOf({ azimuth: 0.7, elevation: 0.4 });
    expect(right.clone().cross(up).distanceTo(out)).toBeLessThan(1e-9);
  });

  it.each([
    ["with perspective", DEEP],
    ["without", FLAT],
  ])("shows its span from top to bottom at the depth of the target, %s", (_, lens) => {
    const [top, side] = places([new THREE.Vector3(0, 2, 0), new THREE.Vector3(1.5, 1, 0)], front, lens);
    expect(top.slice(0, 2)).toEqual([expect.closeTo(0), expect.closeTo(1)]);
    expect(side.slice(0, 2)).toEqual([expect.closeTo(1), expect.closeTo(0)]);
    expect(distanceOf(front, lens)).toBeCloseTo(1 / tan);
  });

  it("sees nothing behind the camera", () => {
    expect(seen([new THREE.Vector3(0, 1, 9)], front, DEEP)).toEqual([null]);
    expect(seen([new THREE.Vector3(0, 1, 9)], front, FLAT)[0]).not.toBeNull();
  });
});

describe("fitting points into a pane", () => {
  const long = corners(0.2, 0.15, 0.9, [0, 0.2, 0.4]); // a body lying along the way to the camera

  it.each([DEEP, FLAT])("is just far enough for them, from any side", (lens) => {
    for (const [azimuth, elevation] of [
      [0, 0],
      [1, 0.3],
      [2.5, -1],
    ]) {
      const sight = fitted(long, { azimuth, elevation }, lens, { x: 0.8, y: 0.9 });
      const [x, y] = [0, 1].map((i) => Math.max(...places(long, sight, lens).map((p) => Math.abs(p[i]))));
      expect(Math.max(x / 0.8, y / 0.9)).toBeCloseTo(1);
      expect(sight.target.toArray()).toEqual([expect.closeTo(0), expect.closeTo(0.2), expect.closeTo(0.4)]);
    }
  });

  it("leaves room to turn round them where that is asked, and no more", () => {
    const sight = fitted(long, front, DEEP, undefined, true);
    const turns = Array.from({ length: 72 }, (_, i) => farthest(long, turned(sight, (i / 36) * Math.PI, 0), DEEP));
    expect(Math.max(...turns)).toBeLessThan(1.01);
    expect(Math.max(...turns)).toBeGreaterThan(0.97);
    expect(spanFor(long, sight, DEEP)).toBeLessThan(sight.span);
  });

  it("moves the picture by as little as brings them into it", () => {
    const aside = { ...front, target: new THREE.Vector3(1.6, 1, 0) };
    const box = corners(0.3, 0.8, 0.1);
    expect(farthest(box, aside, DEEP)).toBeGreaterThan(1);
    const back = centred(box, aside, DEEP);
    expect(farthest(box, back, DEEP)).toBeLessThanOrEqual(1);
    expect(farthest(box, back, DEEP)).toBeGreaterThan(0.97);
    expect(back.target.y).toBeCloseTo(1);
    expect(centred(box, front, DEEP).target).toEqual(front.target); // in it already
  });
});

describe("moving a sight", () => {
  const sight: Sight = { target: new THREE.Vector3(0.1, 1.2, 0), azimuth: 0.6, elevation: 0.2, span: 1.4 };

  it("turns round the target, never over the top", () => {
    expect(turned(front, 0.5, 0)).toMatchObject({ azimuth: -0.5, elevation: 0, span: 2 });
    expect(turned(front, 0, 9).elevation).toBeLessThan(Math.PI / 2);
    expect(turned(front, 0, -9).elevation).toBeGreaterThan(-Math.PI / 2);
  });

  it.each([DEEP, FLAT])("turns points in place, farther back where they would be cut there", (lens) => {
    const middle = new THREE.Vector3(1.1, 1.3, 0.2);
    const long = corners(0.2, 0.3, 0.9, middle.toArray());
    const aside: Sight = { ...front, span: 2.4 };
    const [[x, y]] = places([middle], aside, lens);
    const fill = { x: 0.97, y: 0.97 };
    const turns = Array.from({ length: 24 }, (_, i) => (i / 12) * Math.PI);
    for (const left of turns) {
      const there = turnedInPlace(long, aside, lens, [left, 0.2], fill, 99);
      expect(places([middle], there, lens)[0].slice(0, 2)).toEqual([expect.closeTo(x), expect.closeTo(y)]);
      expect(farthest(long, there, lens)).toBeLessThan(0.971);
    }
    const [side, back] = [Math.PI / 2, Math.PI].map((left) => turnedInPlace(long, aside, lens, [left, 0], fill, 99));
    expect(side.span).toBeGreaterThan(1.2 * back.span);
    // no farther than it is told: there the middle gives way
    const near = turnedInPlace(long, aside, lens, [Math.PI / 2, 0], fill, 2.8);
    expect(near.span).toBe(2.8);
    expect(places([middle], near, lens)[0][0]).toBeLessThan(x - 0.05);
    expect(farthest(long, near, lens)).toBeLessThan(0.98);
  });

  it("tells one that shows the same from one that does not, straight from above too", () => {
    const above: Sight = { ...sight, elevation: Math.PI / 2 };
    for (const s of [sight, above]) {
      expect(alike(s, { ...s, azimuth: s.azimuth + 2 * Math.PI })).toBe(true);
      expect(alike(s, turned(s, 0.004, 0))).toBe(false); // a drag by a pixel
      expect(alike(s, moved(s, 0.002, 0))).toBe(false);
      expect(alike(s, { ...s, span: 1.401 })).toBe(false);
    }
  });

  it("moves in the plane of the picture", () => {
    expect(moved(front, 0.1, -0.2).target.toArray()).toEqual([0.1, 0.8, 0].map((x) => expect.closeTo(x)));
  });

  it.each([DEEP, FLAT])("zooms to a place, which stays where it is in the picture", (lens) => {
    const { right, up } = axesOf(sight);
    const at: [number, number] = [0.5, -0.3];
    const place = sight.target
      .clone()
      .addScaledVector(right, (at[0] * lens.aspect * sight.span) / 2)
      .addScaledVector(up, (at[1] * sight.span) / 2);
    const near = zoomed(sight, lens, 0.5, at);
    expect(near.span).toBe(0.5);
    expect(places([place], near, lens)[0].slice(0, 2)).toEqual(at.map((x) => expect.closeTo(x)));
  });

  it.each([DEEP, FLAT])("takes the target nearer to the camera without a change of the picture", (lens) => {
    const points = corners(0.3, 0.6, 0.2);
    const near = deepened(sight, lens, 0.3);
    expect(near.target.distanceTo(sight.target)).toBeCloseTo(0.3);
    const [was, is] = [sight, near].map((s) => places(points, s, lens));
    was.forEach(([x, y], i) => expect(is[i].slice(0, 2)).toEqual([expect.closeTo(x), expect.closeTo(y)]));
    if (!lens.parallel) expect(deepened(sight, lens, 99)).toBe(sight); // not behind the camera
  });
});
