import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { Glide, rest, run } from "./glide";
import { type Lens, type Sight, seen } from "./sight";

const sight = (x: number, azimuth: number, span: number): Sight => ({
  target: new THREE.Vector3(x, 1, 0),
  azimuth,
  elevation: 0.1,
  span,
});
const near = ({ target, azimuth, elevation, span }: Sight) => ({
  target: expect.objectContaining({ x: expect.closeTo(target.x, 6), y: expect.closeTo(target.y, 6) }),
  azimuth: expect.closeTo(azimuth, 6),
  elevation: expect.closeTo(elevation, 6),
  span: expect.closeTo(span, 6),
});

describe("what is left of a way", () => {
  it("goes from all to nothing, at rest at both ends, and never back", () => {
    expect([rest(0), rest(1), rest(2), run(0), run(1)]).toEqual([1, 0, 0, 0, 0]);
    const slope = (f: (s: number) => number, s: number) => (f(s + 1e-5) - f(s)) / 1e-5;
    expect([slope(rest, 0), slope(rest, 1 - 1e-5), slope(run, 1 - 1e-5)]).toEqual(
      [0, 0, 0].map((x) => expect.closeTo(x, 3)),
    );
    expect(slope(run, 0)).toBeCloseTo(1, 3); // as fast as it was at first
    for (let s = 0; s < 1; s += 0.05) expect(rest(s + 0.05)).toBeLessThan(rest(s));
  });
});

describe("a glide between two sights", () => {
  const [from, to] = [sight(0, 0.2, 2.2), sight(0.8, 1.4, 0.3)];

  it("starts at the one and ends at the other", () => {
    const glide = new Glide(from, to, 0.5);
    expect(glide.at(0, to)).toEqual(near(from));
    expect(glide.at(0.5, to)).toBe(to);
    expect(glide.at(0.499, to).target.x).toBeCloseTo(0.8, 3);
  });

  it("turns the short way round", () => {
    const glide = new Glide(sight(0, 3, 2), sight(0, -3, 2), 0.5);
    const half = glide.at(0.25, sight(0, -3, 2)).azimuth;
    expect(Math.cos(half)).toBeCloseTo(-1); // by the back, not by the front
  });

  it.each([
    ["in", from, to],
    ["out", to, from],
  ])("keeps what a zoom %s is about in the picture all the way", (_, start, goal) => {
    const lens: Lens = { tan: 0.3, aspect: 1, parallel: false };
    const [a, b] = [
      { ...start, azimuth: 0 },
      { ...goal, azimuth: 0 },
    ];
    const glide = new Glide(a, b, 0.5);
    const close = a.span < b.span ? a : b;
    for (let t = 0; t <= 0.5; t += 0.02) {
      const [place] = seen([close.target], glide.at(t, b), lens);
      expect(Math.hypot(place![0], place![1])).toBeLessThan(0.75);
    }
  });

  it("goes on from a glide it takes over, at its speed", () => {
    const first = new Glide(from, to, 0.5);
    const [t, dt] = [0.2, 1e-3];
    const back = sight(-0.4, -0.3, 1.5);
    const next = new Glide(first.at(t, to), back, 0.5, first.before(t, to));
    expect(next.at(0, back)).toEqual(near(first.at(t, to)));
    const speed = (a: Sight, b: Sight) => [
      (b.azimuth - a.azimuth) / dt,
      (b.target.x - a.target.x) / dt,
      Math.log(b.span / a.span) / dt,
    ];
    const was = speed(first.at(t - dt, to), first.at(t, to));
    const is = speed(next.at(0, back), next.at(dt, back));
    is.forEach((v, i) => expect(Math.abs(v - was[i])).toBeLessThan(0.05 * Math.abs(was[i]) + 0.05));
    expect(next.at(0.5, back)).toBe(back);
  });

  it.each([0.05, 0.01, 0.003, 1e-6])(
    "does not swing off where a zoom is taken over by one that is off by %f of its size",
    (by) => {
      const [far, close] = [sight(0, 0, 2.4), sight(0, 0, 0.32)];
      const first = new Glide(far, close, 0.5);
      const now = first.at(0.25, close);
      const aside = { ...close, target: close.target.clone().setX(0.45), span: now.span * (1 + by) };
      const next = new Glide(now, aside, 0.5, first.before(0.25, close));
      for (let t = 0; t <= 0.5; t += 0.01) expect(next.at(t, aside).target.distanceTo(now.target)).toBeLessThan(0.5);
    },
  );

  it("keeps its speed where two choices come before the first of them is drawn", () => {
    const first = new Glide(from, to, 0.5);
    const now = first.at(0.2, to);
    const one = new Glide(now, to, 0.5, first.before(0.2, to));
    const two = new Glide(one.at(0, to), to, 0.5, one.before(0, to)); // at once after it
    expect(two.at(0.05, to).span).toBeCloseTo(one.at(0.05, to).span, 4);
    expect(two.at(0.05, to).span).toBeLessThan(0.97 * now.span);
  });

  it("goes along with a goal that is moved on meanwhile", () => {
    const glide = new Glide(from, to, 0.5);
    const on = { ...to, azimuth: to.azimuth + 0.3 };
    expect(glide.at(0.2, on).azimuth - glide.at(0.2, to).azimuth).toBeCloseTo(0.3);
  });
});
