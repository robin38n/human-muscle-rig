export const SHIFT_LIMIT = 0.001;

const NOWHERE = [Infinity, Infinity, Infinity];
const CELLS_AROUND = 20;
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (v) => Math.hypot(v[0], v[1], v[2]);

export function nearestFinder(points, cell = 0.005) {
  const slots = 2 ** Math.ceil(Math.log2(points.length + 1));
  const first = new Int32Array(slots).fill(-1);
  const next = new Int32Array(points.length);
  const slot = (i, j, k) => (Math.imul(i, 73856093) ^ Math.imul(j, 19349663) ^ Math.imul(k, 83492791)) & (slots - 1);
  points.forEach((p, n) => {
    const s = slot(Math.floor(p[0] / cell), Math.floor(p[1] / cell), Math.floor(p[2] / cell));
    next[n] = first[s];
    first[s] = n;
  });
  return (target) => {
    const [ci, cj, ck] = target.map((v) => Math.floor(v / cell));
    let best = Infinity;
    let found = NOWHERE;
    for (let r = 0; r <= CELLS_AROUND; r++) {
      for (let i = -r; i <= r; i++)
        for (let j = -r; j <= r; j++)
          for (let k = -r; k <= r; k++) {
            if (Math.max(Math.abs(i), Math.abs(j), Math.abs(k)) !== r) continue;
            for (let n = first[slot(ci + i, cj + j, ck + k)]; n >= 0; n = next[n]) {
              const d = norm(sub(points[n], target));
              if (d < best) {
                best = d;
                found = points[n];
              }
            }
          }
      if (best <= r * cell) return found;
    }
    return points.reduce((near, p) => (norm(sub(p, target)) < norm(sub(near, target)) ? p : near), NOWHERE);
  };
}

export function measureFrame(layers, nearest) {
  if (!layers.every(({ reference }) => reference.length)) throw new Error("a layer has no point to measure");
  const measured = layers.map(({ reference, got }) => {
    const find = nearest && nearestFinder(got);
    const vectors = reference.map((r, i) => sub(find ? find(r) : (got[i] ?? NOWHERE), r));
    return { reference, find, vectors };
  });
  const all = measured.flatMap((m) => m.vectors);
  const mean = [0, 1, 2].map((k) => all.reduce((sum, v) => sum + v[k], 0) / all.length);
  return measured.map(({ reference, find, vectors }) => {
    const left = find
      ? reference.map((r) => {
          const shifted = [r[0] + mean[0], r[1] + mean[1], r[2] + mean[2]];
          return norm(sub(find(shifted), shifted));
        })
      : vectors.map((v) => norm(sub(v, mean)));
    return { max: Math.max(...vectors.map(norm)), shift: norm(mean), left: Math.max(...left) };
  });
}

export const measure = (reference, got, nearest) => measureFrame([{ reference, got }], nearest)[0];

export function passes({ max, shift, left }, tolerance, compressed) {
  return compressed ? shift <= SHIFT_LIMIT && left <= tolerance : max <= tolerance;
}
