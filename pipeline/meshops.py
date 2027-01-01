import numpy as np

from . import graph, native
from .tree import Tree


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


def one_a_cell(V, F, apart):
    V, F = np.ascontiguousarray(V, np.float64), _whole(F)
    room = 2 * len(F) + 1024
    while True:
        points, normals = np.empty((room, 3)), np.empty((room, 3))
        many = _kernel("one_a_cell")(V, F, apart, points, normals)
        if many <= room:
            return points[:many].copy(), normals[:many].copy()
        room = many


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


def components(F, n_verts):
    F = _whole(F)
    return graph.parts(n_verts, F[:, :2], F[:, 1:])[1][F[:, 0]]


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


def edges_of(F):
    edges, which = np.empty((3 * len(F), 2), np.int64), np.empty((len(F), 3), np.int64)
    many = _kernel("edges_of")(_whole(F), edges, which)
    return edges[:many].astype(F.dtype), which


def edge_counts(F):
    out = np.zeros(3, np.int64)
    _kernel("edge_counts")(_whole(F), out)
    return tuple(out.tolist())


def refine(V, F, inside):
    edges, which = edges_of(F)
    split = np.zeros(len(edges), bool)
    split[which[inside[F].any(axis=1)].ravel()] = True
    return halved(V, F, edges, which, split)


def generations(n, edges):
    while len(edges):
        later = np.flatnonzero((edges >= n).any(1))
        stop = int(later[0]) if len(later) else len(edges)
        if not stop or (edges[:stop] < 0).any():
            raise ValueError("an edge must start and end at points that already exist")
        yield edges[:stop]
        edges = edges[stop:]
        n += stop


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


def neighbour_mean(pairs, n, own=False):
    a, b = _whole(pairs).T
    itself = np.arange(n if own else 0)
    i, j = np.concatenate([a, b, itself]), np.concatenate([b, a, itself])
    key, count = np.unique(i * n + (n - 1 - j), return_counts=True)
    i = key // n
    share = 1 / np.maximum(np.bincount(i, count, n), 1)
    return graph.Rows.listed(i, n - 1 - key % n, share[i] * count, n)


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


def on_triangles(P, T):
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    u, v, w = b - a, c - a, P - a
    uu, uv, vv = (np.einsum("ni,ni->n", p, q) for p, q in ((u, u), (u, v), (v, v)))
    wu, wv = np.einsum("ni,ni->n", w, u), np.einsum("ni,ni->n", w, v)
    wide = np.maximum(uu * vv - uv * uv, 1e-300)
    s, t = (vv * wu - uv * wv) / wide, (uu * wv - uv * wu) / wide
    out = a + s[:, None] * u + t[:, None] * v
    far = np.where((s >= 0) & (t >= 0) & (s + t <= 1), 0.0, np.inf)
    for start, way in ((a, u), (b, c - b), (a, v)):
        share = np.einsum("ni,ni->n", P - start, way) / np.maximum(np.einsum("ni,ni->n", way, way), 1e-300)
        side = start + np.clip(share, 0, 1)[:, None] * way
        d = np.einsum("ni,ni->n", P - side, P - side)
        nearer = d < far
        out[nearer], far[nearer] = side[nearer], d[nearer]
    return out


def onto(P, V, F, N=None, around=28, aside=0.02):
    T, k = V[F], min(around, len(F))
    which = Tree(T.mean(1)).query(P, k=k)[1].reshape(-1)
    if N is not None:
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        if (
            P.dtype == T.dtype == N.dtype == np.float64
            and P.shape == N.shape == (len(P), 3)
            and T.shape == (len(F), 3, 3)
            and which.max(initial=-1) < len(T)
            and (project := native.projector()) is not None
        ):
            out = np.empty(P.shape)
            data = [np.ascontiguousarray(q) for q in (P, T, N, n)]
            project(*data, np.ascontiguousarray(which, np.int64), len(P), k, aside, out)
            return out
    of = np.repeat(np.arange(len(P)), k)
    Q = on_triangles(P[of], T[which])
    d = np.linalg.norm(Q - P[of], axis=1)
    if N is not None:
        d = d + aside * np.maximum(0.1 - np.einsum("ni,ni->n", N[of], n[which]), 0)
    return Q[d.reshape(len(P), k).argmin(1) + k * np.arange(len(P))]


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
    many, part = graph.parts(len(V), F[:, :2], F[:, 1:])
    if many == 1:
        return V, F
    labels = part[F[:, 0]]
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
    return edge_counts(F)[1:]


def vertex_normals(V, F):
    if V.dtype == np.float64:
        out = np.empty((len(V), 3))
        _kernel("normals")(np.ascontiguousarray(V), _whole(F), out)
        return out
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N, corners = np.zeros_like(V), F.T.ravel()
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
