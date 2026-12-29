// Small dense algebra of the holds, the limbs that reach, the fitting of angles and the lines of the muscles: vectors,
// 3×3 matrices, least squares by singular values (as the pipeline takes it) and a plain elimination.
import * as THREE from "three";
import type { Vec3 } from "./meta";

export const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
/** a + t b */
export const plus = (a: Vec3, b: Vec3, t = 1): Vec3 => [a[0] + t * b[0], a[1] + t * b[1], a[2] + t * b[2]];
export const times = (a: Vec3, t: number): Vec3 => [a[0] * t, a[1] * t, a[2] * t];

export type M3 = number[]; // 3×3, row by row

export const RCOND = 1e-9; // relative cut-off of the pseudo-inverses, as the pipeline's
const STEP_CUT = 1e-6; // and of a limb's step: by the metadata's rounded axes a turn that moves nothing held has 6e-9

export const EYE: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
export const ZERO: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
export const add = (a: M3, b: M3): M3 => a.map((v, i) => v + b[i]);
export const sub = (a: M3, b: M3): M3 => a.map((v, i) => v - b[i]);
export const rows = (a: M3) => [a.slice(0, 3), a.slice(3, 6), a.slice(6, 9)];

export function mul(a: M3, b: M3): M3 {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) out[3 * r + c] += a[3 * r + k] * b[3 * k + c];
  return out;
}

export function apply(a: M3, v: THREE.Vector3): THREE.Vector3 {
  const { x, y, z } = v;
  return v.set(a[0] * x + a[1] * y + a[2] * z, a[3] * x + a[4] * y + a[5] * z, a[6] * x + a[7] * y + a[8] * z);
}

/** The matrix C with C w = w × d. */
export const crossing = (d: THREE.Vector3): M3 => [0, d.z, -d.y, -d.z, 0, d.x, d.y, -d.x, 0];

/** Pseudo-inverse of a symmetric 3×3 matrix: eigenvalues under RCOND times the largest count as zero. */
export function pinvSym(a: M3): M3 {
  const { values, vectors } = eigenSym(a);
  const cut = RCOND * Math.max(...values.map(Math.abs));
  const out = new Array(9).fill(0);
  values.forEach((value, k) => {
    if (Math.abs(value) <= cut) return;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) out[3 * r + c] += (vectors[k][r] * vectors[k][c]) / value;
  });
  return out;
}

// Eigenvalues and unit eigenvectors of a symmetric 3×3 matrix (cyclic Jacobi).
function eigenSym(m: M3) {
  const a = rows(m);
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]; // v[r][k]: component r of eigenvector k
  for (let sweep = 0; sweep < 50; sweep++) {
    if (a[0][1] === 0 && a[0][2] === 0 && a[1][2] === 0) break;
    for (const [p, q] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      if (a[p][q] === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const [akp, akq] = [a[k][p], a[k][q]];
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const [apk, aqk] = [a[p][k], a[q][k]];
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
      }
      a[p][q] = a[q][p] = 0;
      for (let k = 0; k < 3; k++) {
        const [vkp, vkq] = [v[k][p], v[k][q]];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  return { values: [a[0][0], a[1][1], a[2][2]], vectors: [0, 1, 2].map((k) => v.map((row) => row[k])) };
}

/**
 * The step that meets J step = -r by least squares and goes the rest of the way `toward`, within low..high: an
 * angle the step would take past a bound is set to it and the others step again. `svd` keeps the decompositions of
 * J's columns for the halvings of one step, which change only the right-hand side.
 */
export function boundedStep(
  J: number[][],
  r: number[],
  toward: number[],
  low: number[],
  high: number[],
  svd = new Map<string, Decomposition>(),
): number[] {
  const n = toward.length;
  const free = new Array(n).fill(true);
  const step = new Array(n).fill(0);
  for (;;) {
    const columns = [...Array(n).keys()].filter((k) => free[k]);
    if (columns.length) {
      const rhs = r.map((v, i) => -v - J[i].reduce((s, x, k) => s + x * (free[k] ? toward[k] : step[k]), 0));
      const key = columns.join();
      let parts = svd.get(key);
      if (!parts)
        svd.set(
          key,
          (parts = decompose(
            J.map((row) => columns.map((k) => row[k])),
            columns.length,
          )),
        );
      const y = solved(parts, rhs, STEP_CUT);
      columns.forEach((k, c) => (step[k] = y[c] + toward[k]));
    }
    const out = columns.filter((k) => step[k] < low[k] - 1e-12 || step[k] > high[k] + 1e-12);
    if (!out.length) return step;
    for (const k of out) {
      step[k] = THREE.MathUtils.clamp(step[k], low[k], high[k]);
      free[k] = false;
    }
  }
}

/**
 * Least-squares solution of J x = r with the smallest norm, J given as rows of three: singular values
 * under `cut` times the largest count as zero (one-sided Jacobi, accurate for the small ones).
 */
export function lstsq(J: number[][], r: number[], cut = RCOND): number[] {
  return solved(decompose(J, 3), r, cut);
}

/** J's columns turned orthogonal (one-sided Jacobi) with the turns, which `solved` takes for any right-hand side. */
export interface Decomposition {
  cols: Float64Array[];
  v: Float64Array[]; // v[k]: column k of V
  sizes: number[];
}

export function decompose(J: number[][], n: number): Decomposition {
  const m = J.length;
  const cols = Array.from({ length: n }, (_, c) => Float64Array.from(J, (row) => row[c]));
  const v = Array.from({ length: n }, (_, k) => {
    const column = new Float64Array(n);
    column[k] = 1;
    return column;
  });
  // a column this much smaller than the whole is noise (squares near underflow): its pairs never meet the test
  // below, turning it changes no other column, and the cut drops it at the end
  const negligible = cols.reduce((s, c) => s + dotOf(c, c), 0) * 1e-200;
  for (let sweep = 0; sweep < 60; sweep++) {
    let rotated = false;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const cp = cols[p];
        const cq = cols[q];
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let i = 0; i < m; i++) {
          alpha += cp[i] * cp[i];
          beta += cq[i] * cq[i];
          gamma += cp[i] * cq[i];
        }
        if (Math.min(alpha, beta) <= negligible || Math.abs(gamma) <= 1e-13 * Math.sqrt(alpha * beta)) continue;
        rotated = true;
        const zeta = (beta - alpha) / (2 * gamma);
        const t = Math.sign(zeta || 1) / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;
        rotatePair(cp, cq, c, s);
        rotatePair(v[p], v[q], c, s);
      }
    }
    if (!rotated) break;
  }
  const sizes = cols.map((c) => dotOf(c, c));
  return { cols, v, sizes };
}

// columns a and b turned by the angle of cosine c and sine s
function rotatePair(a: Float64Array, b: Float64Array, c: number, s: number) {
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    a[i] = c * x - s * y;
    b[i] = s * x + c * y;
  }
}

function dotOf(a: ArrayLike<number>, b: ArrayLike<number>) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function solved({ cols, v, sizes }: Decomposition, r: number[], rcond = RCOND): number[] {
  const n = cols.length;
  const cut = rcond * Math.sqrt(Math.max(...sizes));
  const x = new Array(n).fill(0);
  cols.forEach((c, k) => {
    if (Math.sqrt(sizes[k]) <= cut) return;
    const share = dotOf(c, r) / sizes[k];
    for (let i = 0; i < n; i++) x[i] += v[k][i] * share;
  });
  return x;
}

/** Solve A x = b for a small dense system (Gaussian elimination with partial pivoting). */
export function solveLinear(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const pivot = M[c][c] || 1e-12;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / pivot;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / (M[r][r] || 1e-12);
  }
  return x;
}
