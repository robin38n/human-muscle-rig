// A sight as numbers: what the view looks at, from which side, and how much it shows. Every way of moving the view makes
// one sight of another (state/framing.ts); the view puts its camera where a sight says (engine/view.ts).
import * as THREE from "three";

/** The side a sight looks from, in radians: azimuth 0 from the front (+Z), a quarter turn on from the figure's left (+X). */
export interface Side {
  azimuth: number;
  elevation: number;
}

export interface Sight extends Side {
  target: THREE.Vector3;
  /** Metres a pane shows from top to bottom, at the depth of the target. */
  span: number;
}

/** What a sight is seen through: the tangent of half the angle from top to bottom, and a pane's width to its height. */
export interface Lens {
  tan: number;
  aspect: number;
  /** Without perspective: as large at any depth. */
  parallel: boolean;
}

/** The share of a pane's half width and half height that may be filled: 1 up to its edges. */
export interface Fill {
  x: number;
  y: number;
}

export const EDGE: Fill = { x: 1, y: 1 };
/** Radians kept off straight up and straight down, so that a camera's place still tells its azimuth. */
const POLE = 1e-3;
const TURNS = 24; // sides a figure is looked at from for the room it takes when it is turned round

/** The ways of the picture in the world: to its right, to its top, and out of it towards the camera. */
export function axesOf({ azimuth, elevation }: Side) {
  const [sa, ca] = [Math.sin(azimuth), Math.cos(azimuth)];
  const [se, ce] = [Math.sin(elevation), Math.cos(elevation)];
  return {
    right: new THREE.Vector3(ca, 0, -sa),
    up: new THREE.Vector3(-sa * se, ce, -ca * se),
    out: new THREE.Vector3(sa * ce, se, ca * ce),
  };
}

/** Whether two sights show the same, but for what no eye sees. */
export function alike(a: Sight, b: Sight): boolean {
  const [from, to] = [axesOf(a), axesOf(b)];
  const off = [from.right.distanceTo(to.right), from.up.distanceTo(to.up), a.target.distanceTo(b.target) / b.span];
  return Math.max(...off, Math.abs(a.span / b.span - 1)) < 1e-4;
}

/** How far the camera is from the target; a parallel sight has no such distance and stands as far as one with perspective. */
export const distanceOf = ({ span }: Pick<Sight, "span">, { tan }: Lens) => span / 2 / tan;

/** Half the height, in metres, that the picture shows `near` metres nearer to the camera than the target. */
export const halfAt = (sight: Sight, lens: Lens, near: number) =>
  lens.parallel ? sight.span / 2 : (distanceOf(sight, lens) - near) * lens.tan;

const _p = new THREE.Vector3();

/** Where points lie in a pane: from -1 at its left and foot to 1 at its right and top; null behind the camera. */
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

/** The share of a pane that points fill: how far from its middle the farthest of them lies, of the way to an edge. */
export const filled = (points: readonly THREE.Vector3[], sight: Sight, lens: Lens): number =>
  Math.max(...seen(points, sight, lens).flatMap((p) => (p ? [Math.abs(p[0]), Math.abs(p[1])] : [])));

/**
 * The least span at which `points` fit the `fill` of a pane that looks at `target` from a side, or, `turning`, from
 * every side at that height, so that a turn round them cuts nothing. `at`: where in the pane the target is, as `seen`
 * has it.
 */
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

// Half the span at which a point `off` the target and `deep` before it is no farther than `most` of the way to either
// edge, the target being `at` a place between the two.
const reach = (off: number, deep: number, most: number, at: number) =>
  Math.max((most * deep + off) / Math.max(most - at, 1e-6), (most * deep - off) / Math.max(most + at, 1e-6));

/** The middle of the box round points. */
const middleOf = (points: readonly THREE.Vector3[]) =>
  new THREE.Box3().setFromPoints(points as THREE.Vector3[]).getCenter(new THREE.Vector3());

/** The sight of `points` from a side that fills the pane with them, the middle of their box as its target. */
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

/**
 * Moved in the picture's plane by as little as brings `points` into the `fill` of the pane; where they do not fit it,
 * their middle into its middle.
 */
export function centred(points: readonly THREE.Vector3[], sight: Sight, lens: Lens, fill: Fill = EDGE): Sight {
  const { right, up } = axesOf(sight);
  const target = sight.target.clone();
  // with perspective a move shifts what is near more than what is far: a few rounds settle it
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

/** Taken round the target: `left` to the camera's left, `up` higher, in radians; never over the top. */
export function turned(sight: Sight, left: number, up: number): Sight {
  const most = Math.PI / 2 - POLE;
  return {
    ...sight,
    azimuth: sight.azimuth - left,
    elevation: THREE.MathUtils.clamp(sight.elevation + up, -most, most),
  };
}

/** Moved in the picture's plane, in metres. */
export function moved(sight: Sight, right: number, up: number): Sight {
  const axes = axesOf(sight);
  return { ...sight, target: sight.target.clone().addScaledVector(axes.right, right).addScaledVector(axes.up, up) };
}

/**
 * Taken round the middle of `points`, which stays where it is in the picture. Where they would not fit the `fill` of the
 * pane there, the view goes back until they do; and where that is farther than a span of `most`, they are moved into it.
 */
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

/** `span` instead of its own, what lies at `at` in the pane (as `seen` has it) and as deep as the target staying there. */
export function zoomed(sight: Sight, lens: Lens, span: number, [x, y]: [number, number] = [0, 0]): Sight {
  const half = (sight.span - span) / 2;
  return { ...moved(sight, x * lens.aspect * half, y * half), span };
}

/** The same picture with the target `by` metres nearer to the camera: what an orbit turns about, and a zoom goes to. */
export function deepened(sight: Sight, lens: Lens, by: number): Sight {
  const away = distanceOf(sight, lens);
  if (!lens.parallel && by > away * 0.9) return sight; // at the camera or behind it
  return {
    ...sight,
    target: sight.target.clone().addScaledVector(axesOf(sight).out, by),
    span: lens.parallel ? sight.span : sight.span * (1 - by / away),
  };
}
