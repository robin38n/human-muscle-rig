import math

import numpy as np

from . import native


def load_obj(data: bytes):
    if in_rust := native.compiled("obj"):
        rows = [data.count(b"\n" + kind) + data.startswith(kind) for kind in (b"v ", b"f ")]
        points, faces = (np.empty((count, 3), kind) for count, kind in zip(rows, (np.float64, np.int64)))
        if not in_rust(np.frombuffer(data, np.uint8), points, faces):
            raise ValueError(NO_TRIANGLES)
        return points, faces
    rows = data.split(b"\n")
    points, faces = ([row[2:] for row in rows if row.startswith(kind)] for kind in (b"v ", b"f "))
    written = b" ".join(faces)
    corners = np.fromstring(written.replace(b"//", b" "), np.int64, sep=" ")
    if written.count(b"//") != 3 * len(faces) or len(corners) != 6 * len(faces) or (corners < 1).any():
        raise ValueError(NO_TRIANGLES)
    return np.fromstring(b" ".join(points), np.float64, sep=" ").reshape(-1, 3), corners.reshape(-1, 6)[:, ::2] - 1


NO_TRIANGLES = "every face of an OBJ file has to be a triangle written as vertex//normal"


def drop_degenerate(F):
    return F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]


def _numbered(rows):
    low = rows.min(axis=0)
    spans = [int(span) for span in rows.max(axis=0) - low + 1]
    if math.prod(spans) >= 2**63:
        return None
    key = np.zeros(len(rows), np.int64)
    for column, span in zip((rows - low).T, spans):
        key = key * span + column
    return key


def unique_rows(rows):
    key = _numbered(rows) if len(rows) else None
    if key is None:
        _, first, inverse = np.unique(rows, axis=0, return_index=True, return_inverse=True)
    else:
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def places(points):
    ranks = [np.unique(along, return_inverse=True)[1] for along in np.transpose(points)]
    return unique_rows(np.stack(ranks, axis=1))


def weld(V, F, tol=1e-6):
    first, inverse = unique_rows(np.round(V / tol).astype(np.int64))
    F = drop_degenerate(inverse[F])
    return compact(V[first], F)


def compact(V, F):
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    used = np.flatnonzero(used)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def components(F, n_verts):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])), shape=(n_verts, n_verts))
    _, labels = connected_components(graph, directed=False)
    return labels[F[:, 0]]


def face_areas(V, F):
    return np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2


def area(V, F):
    return float(face_areas(V, F).sum())


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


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
    edges = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, faces = edges[order], np.tile(np.arange(len(F)), 3)[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    return edges[1:][same], np.stack([faces[:-1][same], faces[1:][same]], axis=1)


def neighbour_mean(pairs, n, own=False):
    from scipy.sparse import coo_matrix, diags, identity

    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    graph = (graph + graph.T).tocsr()
    if own:
        graph = graph + identity(n, format="csr")
    return diags(1.0 / np.maximum(graph.sum(axis=1).A1, 1)) @ graph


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
    return compact(V, F[keep[labels]])


def orient_outward(V, F):
    labels = components(F, len(V))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    signed = np.bincount(labels, weights=np.einsum("ij,ij->i", a, np.cross(b, c)))
    flip = signed[labels] < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def edge_stats(F):
    a, b = (corners.astype(np.int64).ravel() for corners in (F, np.roll(F, -1, axis=1)))
    edges = np.sort(np.minimum(a, b) * (F.max(initial=0) + 1) + np.maximum(a, b))
    counts = np.diff(np.flatnonzero(np.diff(edges, prepend=-1, append=-1)))
    return int((counts == 1).sum()), int((counts > 2).sum())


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
    s = V[:, 0]
    inside = s <= 0
    n_in = inside[F].sum(axis=1)
    out_V = [V]
    out_F = [F[n_in == 3]]
    cache = {}

    def cut(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            t = s[i] / (s[i] - s[j])
            p = V[i] + t * (V[j] - V[i])
            p[0] = 0.0
            cache[key] = len(V) + len(cache)
            new_points.append(p)
        return cache[key]

    new_points, new_faces = [], []
    for tri in F[(n_in == 1) | (n_in == 2)]:
        ins = inside[tri]
        k = int(np.argmax(ins)) if ins.sum() == 1 else int(np.argmin(ins))
        a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
        if ins.sum() == 1:
            new_faces.append((a, cut(a, b), cut(a, c)))
        else:
            ab, ac = cut(b, a), cut(c, a)
            new_faces.extend([(ab, b, c), (ab, c, ac)])
    if new_points:
        out_V.append(np.asarray(new_points))
        out_F.append(np.asarray(new_faces, dtype=np.int64))
    Vc, Fc = np.concatenate(out_V), np.concatenate(out_F)
    return compact(Vc, drop_degenerate(Fc))


def symmetrize_x(V, F, tol=1e-6):
    Vh, Fh = clip_halfspace_x(V, F)
    Vh, Fh = compact(Vh, Fh[(Vh[Fh][:, :, 0] < -tol / 2).any(axis=1)])
    return weld(*merge([(Vh, Fh), mirror_x(Vh, Fh)]), tol=tol)
