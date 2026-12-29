import * as THREE from "three";

export interface Side {
  azimuth: number;
  elevation: number;
}

export interface Sight extends Side {
  target: THREE.Vector3;
  span: number;
}

export interface Lens {
  tan: number;
  aspect: number;
  parallel: boolean;
}

export interface Fill {
  x: number;
  y: number;
}

export const EDGE: Fill = { x: 1, y: 1 };
const POLE = 1e-3;
const TURNS = 24;

export function axesOf({ azimuth, elevation }: Side) {
  const [sa, ca] = [Math.sin(azimuth), Math.cos(azimuth)];
  const [se, ce] = [Math.sin(elevation), Math.cos(elevation)];
  return {
    right: new THREE.Vector3(ca, 0, -sa),
    up: new THREE.Vector3(-sa * se, ce, -ca * se),
    out: new THREE.Vector3(sa * ce, se, ca * ce),
  };
}

export function alike(a: Sight, b: Sight): boolean {
  const [from, to] = [axesOf(a), axesOf(b)];
  const off = [from.right.distanceTo(to.right), from.up.distanceTo(to.up), a.target.distanceTo(b.target) / b.span];
  return Math.max(...off, Math.abs(a.span / b.span - 1)) < 1e-4;
}

export const distanceOf = ({ span }: Pick<Sight, "span">, { tan }: Lens) => span / 2 / tan;

export const halfAt = (sight: Sight, lens: Lens, near: number) =>
  lens.parallel ? sight.span / 2 : (distanceOf(sight, lens) - near) * lens.tan;

const _p = new THREE.Vector3();

export function seen(
  points: readonly THREE.Vector3[],
  sight: Sight,
  lens: Lens,
): ([x: number, y: number, near: number] | null)[] {
  const { right, up, out } = axesOf(sight);
  return points.map((point) => {
    _p.copy(point).sub(sight.target);
    const near = _p.dot(out);
    const half = halfAt(sight, lens, near);
    return half > 0 ? [_p.dot(right) / half / lens.aspect, _p.dot(up) / half, near] : null;
  });
}

export const filled = (points: readonly THREE.Vector3[], sight: Sight, lens: Lens): number =>
  Math.max(...seen(points, sight, lens).flatMap((p) => (p ? [Math.abs(p[0]), Math.abs(p[1])] : [])));

export function spanFor(
  points: readonly THREE.Vector3[],
  { target, ...side }: Omit<Sight, "span">,
  lens: Lens,
  fill: Fill = EDGE,
  turning = false,
  at: [x: number, y: number] = [0, 0],
): number {
  const { right, up, out } = axesOf(side);
  const [sin, cos] = [Math.sin(side.elevation), Math.cos(side.elevation)];
  let least = 0;
  const take = (x: number, y: number, near: number) => {
    const deep = lens.parallel ? 0 : near * lens.tan;
    least = Math.max(least, 2 * reach(x / lens.aspect, deep, fill.x, at[0]), 2 * reach(y, deep, fill.y, at[1]));
  };
  for (const point of points) {
    _p.copy(point).sub(target);
    if (!turning) {
      take(_p.dot(right), _p.dot(up), _p.dot(out));
      continue;
    }
    const radius = Math.hypot(_p.x, _p.z);
    for (let turn = 0; turn < TURNS; turn++) {
      const angle = (turn / TURNS) * 2 * Math.PI;
      const near = radius * Math.cos(angle);
      take(radius * Math.sin(angle), _p.y * cos - near * sin, _p.y * sin + near * cos);
    }
  }
  return least;
}

const reach = (off: number, deep: number, most: number, at: number) =>
  Math.max((most * deep + off) / Math.max(most - at, 1e-6), (most * deep - off) / Math.max(most + at, 1e-6));

const middleOf = (points: readonly THREE.Vector3[]) =>
  new THREE.Box3().setFromPoints(points as THREE.Vector3[]).getCenter(new THREE.Vector3());

export function fitted(
  points: readonly THREE.Vector3[],
  { azimuth, elevation }: Side,
  lens: Lens,
  fill: Fill = EDGE,
  turning = false,
): Sight {
  const sight = { target: middleOf(points), azimuth, elevation };
  return { ...sight, span: spanFor(points, sight, lens, fill, turning) };
}

export function centred(points: readonly THREE.Vector3[], sight: Sight, lens: Lens, fill: Fill = EDGE): Sight {
  const { right, up } = axesOf(sight);
  const target = sight.target.clone();
  for (let round = 0; round < 4; round++) {
    const at = seen(points, { ...sight, target }, lens).filter((p) => p !== null);
    if (!at.length) return sight;
    const [x, y] = [0, 1].map((i) => {
      const [low, high] = [Math.min(...at.map((p) => p[i])), Math.max(...at.map((p) => p[i]))];
      const most = i ? fill.y : fill.x;
      if (high - low > 2 * most) return (low + high) / 2;
      return high > most ? high - most : low < -most ? low + most : 0;
    });
    if (!x && !y) break;
    target.addScaledVector(right, (x * lens.aspect * sight.span) / 2).addScaledVector(up, (y * sight.span) / 2);
  }
  return { ...sight, target };
}

export function turned(sight: Sight, left: number, up: number): Sight {
  const most = Math.PI / 2 - POLE;
  return {
    ...sight,
    azimuth: sight.azimuth - left,
    elevation: THREE.MathUtils.clamp(sight.elevation + up, -most, most),
  };
}

export function moved(sight: Sight, right: number, up: number): Sight {
  const axes = axesOf(sight);
  return { ...sight, target: sight.target.clone().addScaledVector(axes.right, right).addScaledVector(axes.up, up) };
}

export function turnedInPlace(
  points: readonly THREE.Vector3[],
  sight: Sight,
  lens: Lens,
  [left, up]: [left: number, up: number],
  fill: Fill,
  most: number,
): Sight {
  const target = middleOf(points);
  const [x, y, near] = seen([target], sight, lens)[0] ?? [0, 0, 0];
  const next = turned({ ...sight, target, span: 2 * halfAt(sight, lens, near) }, left, up);
  const span = Math.min(Math.max(next.span, spanFor(points, next, lens, fill, false, [x, y])), most);
  return centred(points, moved({ ...next, span }, (-x * lens.aspect * span) / 2, (-y * span) / 2), lens, fill);
}

export function zoomed(sight: Sight, lens: Lens, span: number, [x, y]: [number, number] = [0, 0]): Sight {
  const half = (sight.span - span) / 2;
  return { ...moved(sight, x * lens.aspect * half, y * half), span };
}

export function deepened(sight: Sight, lens: Lens, by: number): Sight {
  const away = distanceOf(sight, lens);
  if (!lens.parallel && by > away * 0.9) return sight;
  return {
    ...sight,
    target: sight.target.clone().addScaledVector(axesOf(sight).out, by),
    span: lens.parallel ? sight.span : sight.span * (1 - by / away),
  };
}
