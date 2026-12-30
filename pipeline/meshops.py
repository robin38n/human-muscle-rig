import math
from dataclasses import dataclass

import numpy as np

from . import native


def _kernel(name):
    return native.compiled("meshes", name)


def _whole(array):
    return np.ascontiguousarray(array, np.int64)


def load_obj(data: bytes):
    rows = [data.count(b"\n" + kind) + data.startswith(kind) for kind in (b"v ", b"f ")]
    points, faces = (np.empty((count, 3), kind) for count, kind in zip(rows, (np.float64, np.int64)))
    if not native.compiled("obj")(np.frombuffer(data, np.uint8), points, faces):
        raise ValueError("every face of an OBJ file has to be a triangle written as vertex//normal")
    return points, faces


def drop_degenerate(F, renumbered=None):
    out = np.empty((len(F), 3), np.int64)
    of = np.zeros(0, np.int64) if renumbered is None else _whole(renumbered)
    many = _kernel("proper")(_whole(F), of, out)
    return out[:many].copy()


def unique_rows(rows):
    rows = _whole(rows)
    first, inverse = np.empty(len(rows), np.int64), np.empty(len(rows), np.int64)
    many = _kernel("told_apart")(rows, rows.shape[1], first, inverse)
    return first[:many].copy(), inverse


def places(points):
    ranks = [np.unique(along, return_inverse=True)[1] for along in np.transpose(points)]
    return unique_rows(np.stack(ranks, axis=1))


def weld(V, F, tol=1e-6):
    first, inverse = unique_rows(np.round(V / tol).astype(np.int64))
    return compact(V.take(first, axis=0), drop_degenerate(F, inverse))


def compact(V, F):
    F, used = np.array(F, np.int64, order="C"), np.empty(len(V), np.int64)
    many = _kernel("used_only")(F, used)
    return V.take(used[:many], axis=0), F


def joined(links, n):
    labels = np.empty(n, np.int32)
    links = _whole(links)
    _kernel("joined")(links, links.shape[1], labels)
    return labels


def components(F, n_verts):
    return joined(F, n_verts)[F[:, 0]]


def _of_faces(V, F, moments):
    out = np.empty(len(F))
    _kernel("of_faces")(np.ascontiguousarray(V), _whole(F), moments, out)
    return out


def face_areas(V, F):
    if V.dtype == np.float64:
        return _of_faces(V, F, moments=False)
    return np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2


def area(V, F):
    return float(face_areas(V, F).sum())


def _moments(V, F):
    if V.dtype == np.float64:
        return _of_faces(V, F, moments=True)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.einsum("ij,ij->i", a, np.cross(b, c))


def volume(V, F):
    return float(_moments(V, F).sum() / 6)


def triangle_tree(V, F):
    import bpy  # noqa: F401
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromPolygons(V.tolist(), F.tolist(), all_triangles=True)


def edges_of(F):
    E = np.sort(np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    first, which = unique_rows(E)
    return E[first], which.reshape(-1, 3)


def refine(V, F, inside):
    edges, which = edges_of(F)
    split = np.zeros(len(edges), bool)
    split[which[inside[F].any(axis=1)].ravel()] = True
    return halved(V, F, edges, which, split)


def halved(V, F, edges, which, split):
    index = np.full(len(edges), -1)
    index[split] = len(V) + np.arange(split.sum())
    mid = index[which]
    a, b, c = F.T
    ab, bc, ca = mid.T
    count = (mid >= 0).sum(axis=1)
    faces = [F[count == 0]]
    f = count == 3
    faces += [np.stack(t, 1) for t in ((a[f], ab[f], ca[f]), (ab[f], b[f], bc[f]), (ca[f], bc[f], c[f]),
                                       (ab[f], bc[f], ca[f]))]  # fmt: skip
    for k in range(3):
        f = (count == 1) & (mid[:, k] >= 0)
        p, q, r = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]
        faces += [np.stack([p, mid[f, k], r], 1), np.stack([mid[f, k], q, r], 1)]
    for k in range(3):
        f = (count == 2) & (mid[:, k] < 0)
        p, q, r = F[f, k], F[f, (k + 1) % 3], F[f, (k + 2) % 3]
        m_qr, m_rp = mid[f, (k + 1) % 3], mid[f, (k + 2) % 3]
        faces.append(np.stack([m_rp, m_qr, r], 1))
        to_qr = np.linalg.norm(V[p] - (V[q] + V[r]) / 2, axis=1)
        to_rp = np.linalg.norm(V[q] - (V[r] + V[p]) / 2, axis=1)
        first = (to_qr < to_rp) | ((to_qr == to_rp) & (V[p][:, 0] + V[q][:, 0] + V[r][:, 0] <= 0))
        faces += [np.where(first[:, None], np.stack([p, q, m_qr], 1), np.stack([p, q, m_rp], 1)),
                  np.where(first[:, None], np.stack([p, m_qr, m_rp], 1), np.stack([m_rp, q, m_qr], 1))]  # fmt: skip
    i, j = edges[split].T
    return np.concatenate([V, (V[i] + V[j]) / 2]), np.concatenate(faces)


def rim(F, n):
    edges = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    a, b = edges.T
    pair = np.minimum(a, b) * n + np.maximum(a, b)
    both = np.sort(2 * pair + (a > b))
    first = np.flatnonzero(np.diff(both >> 1, prepend=-1))
    last = np.append(first[1:], len(both)) - 1
    alone = both[first[both[first] % 2 == both[last] % 2]] >> 1
    at = np.zeros(n, bool)
    at[alone // max(n, 1)] = at[alone % max(n, 1)] = True
    near = np.flatnonzero(at[a] & at[b])
    return edges[near[np.isin(pair[near], alone)]]


def adjacent(F):
    edges, faces = (np.empty((3 * len(F), 2), np.int64) for _ in range(2))
    many = _kernel("shared_edges")(_whole(F), edges, faces)
    return edges[:many].astype(F.dtype), faces[:many].copy()


@dataclass(frozen=True)
class Means:
    starts: np.ndarray
    indices: np.ndarray
    shares: np.ndarray
    nodes: int

    def __matmul__(self, values):
        values = np.ascontiguousarray(values, np.float64)
        if len(values) != self.nodes:
            raise ValueError(f"{len(values)} values for {self.nodes} nodes")
        out = np.empty((len(self.starts) - 1, *values.shape[1:]))
        width = math.prod(values.shape[1:])
        _kernel("averaged")(self.starts, self.indices, self.shares, values, width, out)
        return out

    def __getitem__(self, rows):
        rows = np.arange(len(self.starts) - 1)[rows]
        many = np.diff(self.starts)[rows]
        starts = np.concatenate([[0], np.cumsum(many)])
        at = np.repeat(self.starts[rows] - starts[:-1], many) + np.arange(starts[-1])
        return Means(starts, self.indices[at], self.shares[at], self.nodes)

    def sum(self):
        return self.shares.sum()


def neighbour_mean(pairs, n, own=False):
    pairs = _whole(pairs)
    starts, room = np.empty(n + 1, np.int64), 2 * len(pairs) + n * own
    indices, shares = np.empty(room, np.int64), np.empty(room)
    many = _kernel("neighbours")(pairs, own, starts, indices, shares)
    return Means(starts, indices[:many].copy(), shares[:many].copy(), n)


def surface_points(V, F, spacing):
    corners = np.asarray(V, np.float64)[F]
    longest = np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)
    steps = np.maximum(np.ceil(longest / spacing).astype(int), 1)
    points, faces = [], []
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        inside = i + j <= n
        share = np.stack([i[inside], j[inside], n - i[inside] - j[inside]], axis=1) / n
        points.append(np.einsum("kc,tcx->tkx", share, corners[steps == n]).reshape(-1, 3))
        faces.append(np.repeat(np.flatnonzero(steps == n), len(share)))
    return np.concatenate(points), np.concatenate(faces)


def shell_faces(F):
    used, f = np.unique(F, return_inverse=True)
    f = f.reshape(-1, 3)
    n = len(used)
    a, b = rim(f, n).T
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    wall = np.stack([np.stack([hi, lo, lo + n], axis=1), np.stack([hi, lo + n, hi + n], axis=1)], axis=1)
    wall[a > b] = wall[a > b, :, ::-1]
    return used, np.concatenate([f, f[:, ::-1] + n, wall.reshape(-1, 3)])


def drop_debris(V, F, min_area_fraction=0.002):
    labels = components(F, len(V))
    areas = np.bincount(labels, weights=face_areas(V, F))
    keep = areas >= areas.max() * min_area_fraction
    return compact(V, F.compress(keep[labels], axis=0))


def orient_outward(V, F):
    labels = components(F, len(V))
    flip = np.bincount(labels, weights=_moments(V, F))[labels] < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def edge_stats(F):
    out = np.zeros(2, np.int64)
    _kernel("edge_counts")(_whole(F), out)
    return tuple(out.tolist())


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N, corners = np.zeros_like(V), F.T.ravel()
    if V.dtype == np.float64:
        N = np.stack([np.bincount(corners, np.tile(axis, 3), len(V)) for axis in fn.T], axis=1)
    else:
        np.add.at(N, corners, np.tile(fn, (3, 1)))
    length = np.linalg.norm(N, axis=1)
    lost = length < 1e-12
    if lost.any():
        N[F[:, 0]] = np.where(lost[F[:, 0], None], fn, N[F[:, 0]])
        N[F[:, 1]] = np.where(lost[F[:, 1], None], fn, N[F[:, 1]])
        N[F[:, 2]] = np.where(lost[F[:, 2], None], fn, N[F[:, 2]])
        length = np.linalg.norm(N, axis=1)
    N[length < 1e-12] = (0.0, 1.0, 0.0)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def mirror_x(V, F):
    return V * np.array([-1.0, 1.0, 1.0]), F[:, [0, 2, 1]]


def merge(meshes):
    Vs, Fs, offset = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + offset)
        offset += len(V)
    return np.concatenate(Vs), np.concatenate(Fs)


def clip_halfspace_x(V, F):
    V, F = np.ascontiguousarray(V, np.float64), _whole(F)
    cuts, pieces, made = np.empty((2 * len(F), 3)), np.empty((2 * len(F), 3), np.int64), np.zeros(2, np.int64)
    _kernel("clipped")(V, F, cuts, pieces, made)
    points, faces = made.tolist()
    return compact(np.concatenate([V, cuts[:points]]), drop_degenerate(pieces[:faces]))


def symmetrize_x(V, F, tol=1e-6):
    Vh, Fh = clip_halfspace_x(V, F)
    off = Vh[:, 0] < -tol / 2
    Vh, Fh = compact(Vh, Fh.compress(off.take(Fh[:, 0]) | off.take(Fh[:, 1]) | off.take(Fh[:, 2]), axis=0))
    return weld(*merge([(Vh, Fh), mirror_x(Vh, Fh)]), tol=tol)
