// Where a figure that lies on a level plane comes to rest: it rolls onto what touches it (`rest`, `_hull` and `_tip`
// in pipeline/pose.py).
import * as THREE from "three";

export const REST_TOUCH = 1e-6; // metres: a vertex this near the plane touches it while a lying figure rolls
const REST_STEPS = 100; // rolls at most; each brings one more vertex down

const _m = new THREE.Matrix4();

/**
 * The move that brings a figure to rest on the level plane at `height`, as a body settles (`rest` in
 * pipeline/pose.py): its surface points `P` (x, y, z each) and its centre of mass `c`, both moved in place, and the
 * move x -> R x + T. Set down on its lowest point in the tilt its own angles give it, the figure rolls about the point
 * of what touches the plane that lies nearest its centre of mass seen from above, or about the edge of it on which that
 * point lies, the way that lowers the centre of mass, until one more vertex comes down; and so on until the centre of
 * mass lies within the convex hull of what touches (every vertex within REST_TOUCH of the plane) seen from above.
 */
export function rolled(P: Float64Array, c: THREE.Vector3, height: number): { R: THREE.Matrix3; T: THREE.Vector3 } {
  const n = P.length / 3;
  const R = new THREE.Matrix3(); // the figure's move so far: x -> R x + T
  const T = new THREE.Vector3();
  const lower = () => {
    let low = Infinity;
    for (let i = 1; i < P.length; i += 3) low = Math.min(low, P[i]);
    const down = height - low;
    for (let i = 1; i < P.length; i += 3) P[i] += down;
    c.y += down;
    T.y += down;
  };
  lower();
  const touching = new Uint8Array(n);
  for (let s = 0; s < REST_STEPS; s++) {
    const touched: [number, number][] = [];
    for (let i = 0; i < n; i++) {
      touching[i] = P[3 * i + 1] < height + REST_TOUCH ? 1 : 0;
      if (touching[i]) touched.push([P[3 * i], P[3 * i + 2]]);
    }
    const tip = tipOver(hull2(touched), [c.x, c.z]);
    if (!tip) break;
    const p = new THREE.Vector3(tip.at[0], height, tip.at[1]);
    const out = new THREE.Vector3(c.x - p.x, 0, c.z - p.z); // level, from the pivot towards the centre of mass
    if (tip.along) {
      const along = new THREE.Vector3(tip.along[0], 0, tip.along[1]);
      out.addScaledVector(along, -out.dot(along));
    }
    out.normalize();
    let angle = Infinity; // the turn that brings the first vertex beyond the pivot down
    for (let i = 0; i < n; i++) {
      const u = (P[3 * i] - p.x) * out.x + (P[3 * i + 2] - p.z) * out.z;
      if (u > 1e-12 && !touching[i]) angle = Math.min(angle, Math.atan2(P[3 * i + 1] - height, u));
    }
    if (angle === Infinity) break;
    const axis = new THREE.Vector3(0, 1, 0).cross(out);
    const step = new THREE.Matrix3().setFromMatrix4(_m.makeRotationAxis(axis, angle));
    const v = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      v.set(P[3 * i], P[3 * i + 1], P[3 * i + 2])
        .sub(p)
        .applyMatrix3(step)
        .add(p);
      P.set([v.x, v.y, v.z], 3 * i);
    }
    c.sub(p).applyMatrix3(step).add(p);
    R.premultiply(step);
    T.sub(p).applyMatrix3(step).add(p);
    lower();
  }
  return { R, T };
}

/**
 * Corners of the convex hull of 2-D points, counterclockwise; the two ends where they lie on a line, or the one
 * (`_hull` in pipeline/pose.py).
 */
export function hull2(points: [number, number][]): [number, number][] {
  const sorted = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const unique = sorted.filter((p, i) => !i || p[0] !== sorted[i - 1][0] || p[1] !== sorted[i - 1][1]);
  if (unique.length < 3) return unique;
  const chain = (seq: [number, number][]) => {
    const out: [number, number][] = [];
    for (const p of seq) {
      while (out.length >= 2) {
        const [a, b] = [out.at(-2)!, out.at(-1)!];
        if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0) break;
        out.pop();
      }
      out.push(p);
    }
    return out.slice(0, -1);
  };
  return [...chain(unique), ...chain([...unique].reverse())];
}

/**
 * Where a figure that rests on `corners` (`hull2`) tips over with its centre of mass above `g`: null where `g` lies
 * within them; else the point of them nearest `g` and, where that lies within an edge, the edge's unit direction
 * (`_tip` in pipeline/pose.py).
 */
export function tipOver(
  corners: [number, number][],
  g: [number, number],
): { at: [number, number]; along: [number, number] | null } | null {
  const n = corners.length;
  const next = (k: number) => corners[(k + 1) % n];
  if (n >= 3 && corners.every((a, k) => (next(k)[0] - a[0]) * (g[1] - a[1]) - (next(k)[1] - a[1]) * (g[0] - a[0]) >= 0))
    return null;
  let best = { dist: Infinity, at: corners[0], along: null as [number, number] | null };
  for (let k = 0; k < (n >= 3 ? n : n - 1); k++) {
    const a = corners[k];
    const d = [next(k)[0] - a[0], next(k)[1] - a[1]];
    const length = Math.hypot(d[0], d[1]);
    const t = Math.min(1, Math.max(0, ((g[0] - a[0]) * d[0] + (g[1] - a[1]) * d[1]) / (length * length)));
    const at: [number, number] = [a[0] + t * d[0], a[1] + t * d[1]];
    const dist = Math.hypot(g[0] - at[0], g[1] - at[1]);
    if (dist < best.dist) best = { dist, at, along: t > 0 && t < 1 ? [d[0] / length, d[1] / length] : null };
  }
  return { at: best.at, along: best.along };
}
