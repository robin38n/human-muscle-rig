// How far the skinned positions of a GLB lie from the reference, and whether that passes (tools/viewer-skin-check.mjs).
//
// A compressed GLB (meshopt) keeps the root's translation to 12 bits per axis: for a root 1 to 2 m from the origin
// that is up to 0.49 mm off in each axis, 0.85 mm together, a shift of the whole figure that no view shows. A frame
// of such a file is therefore judged in two measures: the shift (the mean deviation over the frame's vertices, of
// all its layers together: a layer that lies off the others is deformation, not a shift),
// which may be 1 mm, under a pixel of the closest view an app gives (0.9 m of body over 760 px: 1.2 mm), and the
// deviation left once the shift is taken out, the skin's own error, which keeps the limit of the other files.
// An uncompressed file has no such shift: its deviation keeps the limit as it is (ADR 36).

export const SHIFT_LIMIT = 0.001; // metres

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const norm = (v) => Math.hypot(v[0], v[1], v[2]);

// The nearest of `points`, found through a uniform grid instead of a full scan. The points of a cell hang together in a
// chain that begins in the cell's slot of a hash table; cells that share a slot only add points to look at.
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
    let found = null;
    for (let r = 0; r <= 200; r++) {
      // the shell of cells r away; any point beyond it is at least r cells from the target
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
      if (best <= r * cell) break;
    }
    return found;
  };
}

// The layers of one frame, each `{ reference, got }`: per layer, the largest deviation, the shift of the whole frame
// (the length of the mean of the vectors from the reference points to the skinned ones, over all layers) and the
// largest deviation left once that shift is taken out. Vertex by vertex, or, where the file's vertices are reordered
// (`nearest`), each reference point is matched to the nearest skinned vertex of its layer; the shift is taken out of
// the reference point before it is matched again: a vertex of another structure that lies nearer than its own would
// otherwise count the whole shift as deformation.
export function measureFrame(layers, nearest) {
  const measured = layers.map(({ reference, got }) => {
    const find = nearest && nearestFinder(got);
    const vectors = find ? reference.map((r) => sub(find(r), r)) : got.map((p, i) => sub(p, reference[i]));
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

// A frame of one layer.
export const measure = (reference, got, nearest) => measureFrame([{ reference, got }], nearest)[0];

// Whether frames measured so pass: a compressed file by its shift and what is left, the others by the largest
// deviation, all against `tolerance` (the skin's own).
export function passes({ max, shift, left }, tolerance, compressed) {
  return compressed ? shift <= SHIFT_LIMIT && left <= tolerance : max <= tolerance;
}
